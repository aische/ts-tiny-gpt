/**
 * Sparse autoencoders on MLP activations (spec §9.7, issue 901), after
 * "Towards Monosemanticity" (Bricken et al., Anthropic 2023).
 *
 * A layer's MLP has d_ff neurons, but it may represent more features than
 * that, each spread over many neurons ("superposition"). An SAE looks for
 * them: it rewrites each activation vector x as a sparse, non-negative
 * combination of m > d_ff learned directions,
 *
 *   f  = ReLU(W_enc (x − b_dec) + b_enc)        (m feature activations)
 *   x̂  = W_dec f + b_dec                        (reconstruction)
 *   loss = ‖x − x̂‖² + λ ‖f‖₁                    (mean over tokens)
 *
 * with every decoder direction (row of W_dec) kept at unit norm, so the L1
 * penalty cannot be dodged by shrinking f and growing W_dec.
 *
 * Inputs are scaled by one constant so that their mean squared norm is
 * d_in; λ then means the same for any site.
 *
 * Training uses the autograd engine (src/autograd); encoding and decoding
 * for analysis run on the plain kernels.
 */
import { backward, noGrad, zeroGrad } from '../autograd/graph';
import { add, matmul, mul, relu, scale, sum } from '../autograd/ops';
import { decodeSafetensors, encodeSafetensors } from '../io/safetensors';
import type { GPT } from '../model/gpt';
import { AdamW } from '../optim/adamw';
import { getBackend } from '../tensor/backend';
import { type Tensor, zeros } from '../tensor/tensor';
import { evalBatches } from '../training/batching';
import { Rng } from '../util/rng';
import type { HookSpec } from './ablation';
import { sweepWindows } from './neurons';

export class SparseAutoencoder {
  readonly dIn: number;
  readonly nFeatures: number;
  /** [d_in, m]: x · W_enc gives the pre-activations. */
  readonly wEnc: Tensor;
  readonly bEnc: Tensor;
  /** [m, d_in]: row i is feature i's direction (unit norm). */
  readonly wDec: Tensor;
  readonly bDec: Tensor;
  /** Inputs are multiplied by this before encoding; reconstructions divided. */
  inputScale = 1;

  constructor(dIn: number, nFeatures: number) {
    this.dIn = dIn;
    this.nFeatures = nFeatures;
    const p = (shape: number[], name: string) => zeros(shape, 'f32', { requiresGrad: true, name });
    this.wEnc = p([dIn, nFeatures], 'w_enc');
    this.bEnc = p([nFeatures], 'b_enc');
    this.wDec = p([nFeatures, dIn], 'w_dec');
    this.bDec = p([dIn], 'b_dec');
  }

  parameters(): Tensor[] {
    return [this.wEnc, this.bEnc, this.wDec, this.bDec];
  }

  /**
   * Initialize from the training data (`rows` × d_in, raw scale): the input
   * scale; b_dec at the data mean; decoder directions random unit vectors,
   * the encoder their transpose; b_enc zero.
   */
  initialize(data: Float32Array, rows: number, seed: string): void {
    const d = this.dIn;
    const m = this.nFeatures;
    let sq = 0;
    const mu = new Float64Array(d);
    for (let r = 0; r < rows; r++)
      for (let i = 0; i < d; i++) {
        const v = data[r * d + i] as number;
        sq += v * v;
        mu[i] = (mu[i] as number) + v;
      }
    this.inputScale = Math.sqrt((d * rows) / sq);
    for (let i = 0; i < d; i++) this.bDec.data[i] = ((mu[i] as number) / rows) * this.inputScale;
    const rng = new Rng(seed);
    for (let j = 0; j < m; j++) {
      const row = Float64Array.from({ length: d }, () => rng.normal());
      const n = Math.hypot(...row);
      for (let i = 0; i < d; i++) {
        const v = (row[i] as number) / n;
        this.wDec.data[j * d + i] = v;
        this.wEnc.data[i * m + j] = v;
      }
    }
    this.bEnc.data.fill(0);
  }

  /** Training loss on a batch of scaled inputs x [N, d_in]. */
  loss(
    x: Tensor,
    l1: number,
  ): { loss: Tensor; mse: number; l1: number; l0: number; f: Tensor; xHat: Tensor } {
    const N = x.shape[0] as number;
    const centered = add(x, scale(this.bDec, -1));
    const f = relu(add(matmul(centered, this.wEnc), this.bEnc));
    const xHat = add(matmul(f, this.wDec), this.bDec);
    const diff = add(xHat, scale(x, -1));
    const mse = scale(sum(mul(diff, diff)), 1 / N);
    const sparsity = scale(sum(f), 1 / N);
    let active = 0;
    for (let i = 0; i < f.data.length; i++) if ((f.data[i] as number) > 0) active++;
    return {
      loss: add(mse, scale(sparsity, l1)),
      mse: mse.item(),
      l1: sparsity.item(),
      l0: active / N,
      f,
      xHat,
    };
  }

  /**
   * Remove the part of each decoder row's gradient that would only change
   * the row's length (which `normalizeDecoder` undoes anyway).
   */
  projectDecoderGrad(): void {
    const g = this.wDec.grad?.data;
    if (!g) return;
    const w = this.wDec.data;
    const d = this.dIn;
    for (let j = 0; j < this.nFeatures; j++) {
      let dot = 0;
      for (let i = 0; i < d; i++) dot += (g[j * d + i] as number) * (w[j * d + i] as number);
      for (let i = 0; i < d; i++)
        g[j * d + i] = (g[j * d + i] as number) - dot * (w[j * d + i] as number);
    }
  }

  /** Scale every decoder row back to unit norm. */
  normalizeDecoder(): void {
    const w = this.wDec.data;
    const d = this.dIn;
    for (let j = 0; j < this.nFeatures; j++) {
      let n = 0;
      for (let i = 0; i < d; i++) n += (w[j * d + i] as number) ** 2;
      n = Math.sqrt(n);
      if (n > 0) for (let i = 0; i < d; i++) w[j * d + i] = (w[j * d + i] as number) / n;
    }
  }

  /** Feature activations (rows × m) of raw inputs (rows × d_in). */
  encode(x: ArrayLike<number>, rows: number): Float32Array {
    const d = this.dIn;
    const m = this.nFeatures;
    const centered = new Float32Array(rows * d);
    for (let r = 0; r < rows; r++)
      for (let i = 0; i < d; i++)
        centered[r * d + i] =
          (x[r * d + i] as number) * this.inputScale - (this.bDec.data[i] as number);
    const f = new Float32Array(rows * m);
    getBackend().matmul(centered, this.wEnc.data, f, rows, d, m);
    for (let r = 0; r < rows; r++)
      for (let j = 0; j < m; j++) {
        const v = (f[r * m + j] as number) + (this.bEnc.data[j] as number);
        f[r * m + j] = Math.max(v, 0);
      }
    return f;
  }

  /** Reconstructions (rows × d_in, raw scale) from feature activations (rows × m). */
  decode(f: Float32Array, rows: number): Float32Array {
    const d = this.dIn;
    const out = new Float32Array(rows * d);
    getBackend().matmul(f, this.wDec.data, out, rows, this.nFeatures, d);
    for (let r = 0; r < rows; r++)
      for (let i = 0; i < d; i++)
        out[r * d + i] =
          ((out[r * d + i] as number) + (this.bDec.data[i] as number)) / this.inputScale;
    return out;
  }

  /** Weights as safetensors (with the input scale and shape as metadata). */
  toSafetensors(metadata: Record<string, string> = {}): Uint8Array {
    return encodeSafetensors(
      { w_enc: this.wEnc, b_enc: this.bEnc, w_dec: this.wDec, b_dec: this.bDec },
      { ...metadata, input_scale: String(this.inputScale), format: 'tinygpt-sae' },
    );
  }

  static fromSafetensors(bytes: Uint8Array | ArrayBuffer): SparseAutoencoder {
    const { tensors, metadata } = decodeSafetensors(bytes);
    const wDec = tensors.w_dec;
    if (metadata.format !== 'tinygpt-sae' || !wDec) throw new Error('not a TinyGPT SAE file');
    const [m, d] = wDec.shape as [number, number];
    const sae = new SparseAutoencoder(d, m);
    for (const [name, t] of [
      ['w_enc', sae.wEnc],
      ['b_enc', sae.bEnc],
      ['w_dec', sae.wDec],
      ['b_dec', sae.bDec],
    ] as const)
      t.data.set((tensors[name] as Tensor).data);
    sae.inputScale = Number(metadata.input_scale);
    return sae;
  }
}

/**
 * MLP activations (`blocks.<layer>.mlp.hook_post`) of every counted token
 * in windows over `tokens` (as in the neuron sweep: each window gives its
 * tokens at least `minContext` tokens of context). With `maxTokens`, only
 * every k-th window is used, so the sample spans the whole text.
 */
export function collectActivations(
  model: GPT,
  tokens: ArrayLike<number>,
  layer: number,
  options: { seqLen?: number; minContext?: number; batchSize?: number; maxTokens?: number } = {},
): { data: Float32Array; rows: number; positions: Int32Array } {
  const { seqLen = model.config.nCtx, minContext = 32, batchSize = 8, maxTokens } = options;
  const all = sweepWindows(tokens.length, seqLen, minContext);
  const counted = (w: (typeof all)[number]) => w.length - Math.max(0, w.countFrom);
  const total = all.reduce((s, w) => s + counted(w), 0);
  const every = maxTokens ? Math.max(1, Math.ceil(total / maxTokens)) : 1;
  const windows = all.filter((_, i) => i % every === 0);
  const rows = windows.reduce((s, w) => s + counted(w), 0);
  const dFF = model.config.dFF;
  const data = new Float32Array(rows * dFF);
  const positions = new Int32Array(rows);
  const site = `blocks.${layer}.mlp.hook_post`;
  let row = 0;
  for (let w0 = 0; w0 < windows.length; ) {
    const len = (windows[w0] as { length: number }).length;
    let w1 = w0;
    while (w1 < windows.length && w1 - w0 < batchSize && windows[w1]?.length === len) w1++;
    const batch = windows.slice(w0, w1);
    const ids = new Int32Array(batch.length * len);
    batch.forEach((w, b) => {
      for (let t = 0; t < len; t++) ids[b * len + t] = tokens[w.start + t] as number;
    });
    let act: Float32Array | Float64Array | null = null;
    noGrad(() =>
      model.hooks.scoped(
        [
          [
            site,
            (a) => {
              act = a.data;
              return undefined;
            },
          ],
        ],
        () => model.forward(ids, { B: batch.length, T: len }),
      ),
    );
    const a = act as unknown as Float32Array;
    batch.forEach((w, b) => {
      for (let t = Math.max(0, w.countFrom); t < len; t++) {
        data.set(a.subarray((b * len + t) * dFF, (b * len + t + 1) * dFF), row * dFF);
        positions[row++] = w.start + t;
      }
    });
    w0 = w1;
  }
  return { data, rows, positions };
}

export interface TrainOptions {
  /** Passes over the data. */
  epochs: number;
  batchSize: number;
  lr: number;
  /** L1 coefficient λ (on scaled inputs). */
  l1: number;
  /** Fraction of the steps over which λ rises linearly from 0 (default 0.05). */
  l1Warmup?: number;
  /** Fraction of the steps at the end over which the learning rate decays linearly to 0 (default 0.2). */
  lrDecay?: number;
  seed: string;
  /**
   * Resample dead features at these fractions of training (e.g. [0.25, 0.5]):
   * a feature that did not fire since the previous resampling gets a new
   * direction pointing at an input the SAE reconstructs badly. Default none.
   */
  resampleAt?: number[];
  /** Called every `logEvery` steps with the mean metrics since the last call. */
  logEvery?: number;
  onLog?: (entry: TrainLog) => void;
}

export interface TrainLog {
  step: number;
  steps: number;
  /** Mean squared reconstruction error per token (sum over dimensions, scaled inputs). */
  mse: number;
  /** Mean ‖f‖₁ per token. */
  l1: number;
  /** Mean number of active features per token. */
  l0: number;
  /** Fraction of the variance explained, on these batches. */
  fve: number;
  /** Features resampled since the previous entry. */
  resampled: number;
}

/**
 * Give dead features new directions (after "Towards Monosemanticity"):
 * pick inputs with probability proportional to their squared reconstruction
 * error; each dead feature's decoder row becomes the normalized residual
 * x − x̂ of one of them, its encoder column the same direction scaled to
 * 0.2 × the mean encoder norm of the live features, its bias 0, and its
 * optimizer state is reset.
 */
function resampleDead(
  sae: SparseAutoencoder,
  opt: AdamW,
  data: Float32Array,
  rows: number,
  dead: number[],
  rng: Rng,
): void {
  const d = sae.dIn;
  const m = sae.nFeatures;
  const sample = Math.min(rows, 8192);
  const picks = Int32Array.from({ length: sample }, () => rng.int(rows));
  const x = new Float32Array(sample * d);
  picks.forEach((row, r) => {
    for (let i = 0; i < d; i++) x[r * d + i] = data[row * d + i] as number;
  });
  const xHat = sae.decode(sae.encode(x, sample), sample);
  const weight = new Float64Array(sample);
  let total = 0;
  for (let r = 0; r < sample; r++) {
    let e = 0;
    for (let i = 0; i < d; i++) e += ((x[r * d + i] as number) - (xHat[r * d + i] as number)) ** 2;
    weight[r] = e * e;
    total += e * e;
  }
  const deadSet = new Set(dead);
  let encNorm = 0;
  for (let j = 0; j < m; j++) {
    if (deadSet.has(j)) continue;
    let n = 0;
    for (let i = 0; i < d; i++) n += (sae.wEnc.data[i * m + j] as number) ** 2;
    encNorm += Math.sqrt(n);
  }
  encNorm /= Math.max(1, m - dead.length);
  const state = opt.state();
  const [mEnc, mBenc, mDec] = state.m as Float32Array[];
  const [vEnc, vBenc, vDec] = state.v as Float32Array[];
  for (const j of dead) {
    let u = rng.uniform() * total;
    let r = 0;
    while (r < sample - 1 && u >= (weight[r] as number)) u -= weight[r++] as number;
    const dir = Float64Array.from(
      { length: d },
      (_, i) => (x[r * d + i] as number) - (xHat[r * d + i] as number),
    );
    const n = Math.hypot(...dir) || 1;
    for (let i = 0; i < d; i++) {
      const v = (dir[i] as number) / n;
      sae.wDec.data[j * d + i] = v;
      sae.wEnc.data[i * m + j] = v * 0.2 * encNorm;
      for (const a of [mEnc, vEnc]) (a as Float32Array)[i * m + j] = 0;
      for (const a of [mDec, vDec]) (a as Float32Array)[j * d + i] = 0;
    }
    sae.bEnc.data[j] = 0;
    for (const a of [mBenc, vBenc]) (a as Float32Array)[j] = 0;
  }
  opt.loadState(state);
}

/** Train with AdamW (no weight decay) on shuffled rows of `data` (raw scale). Returns the log. */
export function trainSae(
  sae: SparseAutoencoder,
  data: Float32Array,
  rows: number,
  options: TrainOptions,
): TrainLog[] {
  const {
    epochs,
    batchSize,
    lr,
    l1,
    l1Warmup = 0.05,
    lrDecay = 0.2,
    seed,
    logEvery = 50,
    resampleAt = [],
  } = options;
  const d = sae.dIn;
  const rng = new Rng(seed);
  const perEpoch = Math.floor(rows / batchSize);
  const steps = perEpoch * epochs;
  const opt = new AdamW(sae.parameters(), { lr, betas: [0.9, 0.999] });
  // Variance of the scaled data, for the fraction of variance explained.
  const mean = new Float64Array(d);
  for (let r = 0; r < rows; r++)
    for (let i = 0; i < d; i++) mean[i] = (mean[i] as number) + (data[r * d + i] as number) / rows;
  let variance = 0;
  for (let r = 0; r < rows; r++)
    for (let i = 0; i < d; i++)
      variance += ((data[r * d + i] as number) - (mean[i] as number)) ** 2;
  variance = (variance / rows) * sae.inputScale ** 2;

  const log: TrainLog[] = [];
  let acc = { mse: 0, l1: 0, l0: 0, n: 0 };
  const m = sae.nFeatures;
  /** Whether each feature fired since the last resampling. */
  const fired = new Uint8Array(m);
  const resampleSteps = new Set(resampleAt.map((f) => Math.round(f * steps)));
  let resampled = 0;
  const order = Int32Array.from({ length: rows }, (_, i) => i);
  const x = zeros([batchSize, d]);
  let step = 0;
  for (let epoch = 0; epoch < epochs; epoch++) {
    // Fisher–Yates shuffle, seeded.
    for (let i = rows - 1; i > 0; i--) {
      const j = rng.int(i + 1);
      const t = order[i] as number;
      order[i] = order[j] as number;
      order[j] = t;
    }
    for (let b = 0; b < perEpoch; b++, step++) {
      for (let r = 0; r < batchSize; r++) {
        const src = (order[b * batchSize + r] as number) * d;
        for (let i = 0; i < d; i++) x.data[r * d + i] = (data[src + i] as number) * sae.inputScale;
      }
      const lambda = l1 * Math.min(1, step / Math.max(1, l1Warmup * steps));
      const decayFrom = steps * (1 - lrDecay);
      opt.lr = step < decayFrom ? lr : (lr * (steps - step)) / (steps - decayFrom);
      zeroGrad(sae.parameters());
      const out = sae.loss(x, lambda);
      backward(out.loss);
      sae.projectDecoderGrad();
      opt.step();
      sae.normalizeDecoder();
      acc = { mse: acc.mse + out.mse, l1: acc.l1 + out.l1, l0: acc.l0 + out.l0, n: acc.n + 1 };
      const f = out.f.data;
      for (let i = 0; i < f.length; i++) if ((f[i] as number) > 0) fired[i % m] = 1;
      if (resampleSteps.has(step + 1)) {
        const dead = [...fired.keys()].filter((j) => fired[j] === 0);
        if (dead.length > 0) resampleDead(sae, opt, data, rows, dead, rng);
        resampled += dead.length;
        fired.fill(0);
      }
      if ((step + 1) % logEvery === 0 || step === steps - 1) {
        const entry = {
          step: step + 1,
          steps,
          mse: acc.mse / acc.n,
          l1: acc.l1 / acc.n,
          l0: acc.l0 / acc.n,
          fve: 1 - acc.mse / acc.n / variance,
          resampled,
        };
        resampled = 0;
        log.push(entry);
        options.onLog?.(entry);
        acc = { mse: 0, l1: 0, l0: 0, n: 0 };
      }
    }
  }
  return log;
}

export interface SaeEvaluation {
  rows: number;
  /** Mean squared error per token (sum over dimensions), raw scale. */
  mse: number;
  /** 1 − MSE / variance of the inputs. */
  fve: number;
  /** Mean active features per token. */
  l0: number;
  /** Per feature: fraction of tokens on which it is active. */
  frequency: Float64Array;
  /** Features never active on these rows. */
  dead: number;
  /** Features active on more than 10% of the rows. */
  dense: number;
}

/** Reconstruction and sparsity on held-out activations (raw scale). */
export function evaluateSae(
  sae: SparseAutoencoder,
  data: Float32Array,
  rows: number,
  chunk = 1024,
): SaeEvaluation {
  const d = sae.dIn;
  const m = sae.nFeatures;
  const mean = new Float64Array(d);
  for (let r = 0; r < rows; r++)
    for (let i = 0; i < d; i++) mean[i] = (mean[i] as number) + (data[r * d + i] as number) / rows;
  let se = 0;
  let variance = 0;
  let active = 0;
  const counts = new Float64Array(m);
  for (let r0 = 0; r0 < rows; r0 += chunk) {
    const n = Math.min(chunk, rows - r0);
    const x = data.subarray(r0 * d, (r0 + n) * d);
    const f = sae.encode(x, n);
    const xHat = sae.decode(f, n);
    for (let i = 0; i < n * d; i++) {
      se += ((x[i] as number) - (xHat[i] as number)) ** 2;
      variance += ((x[i] as number) - (mean[i % d] as number)) ** 2;
    }
    for (let i = 0; i < n * m; i++)
      if ((f[i] as number) > 0) {
        active++;
        counts[i % m] = (counts[i % m] as number) + 1;
      }
  }
  const frequency = counts.map((c) => c / rows);
  return {
    rows,
    mse: se / rows,
    fve: 1 - se / variance,
    l0: active / rows,
    frequency,
    dead: frequency.filter((f) => f === 0).length,
    dense: frequency.filter((f) => f > 0.1).length,
  };
}

/** Hook replacing `blocks.<layer>.mlp.hook_post` by its SAE reconstruction. */
export function spliceSae(sae: SparseAutoencoder, layer: number): HookSpec {
  return [
    `blocks.${layer}.mlp.hook_post`,
    (act) => {
      const rows = act.numel / sae.dIn;
      const out = zeros(act.shape, act.dtype);
      out.data.set(sae.decode(sae.encode(act.data, rows), rows));
      return out;
    },
  ];
}

/**
 * How much of the model's next-token loss the SAE keeps when its
 * reconstruction replaces the MLP activations: loss recovered =
 * (L_ablated − L_sae) / (L_ablated − L_clean), against zero- and
 * mean-ablating the whole layer (1 = as good as the real activations).
 */
export function lossRecovered(
  model: GPT,
  tokens: ArrayLike<number>,
  sae: SparseAutoencoder,
  layer: number,
  means: ArrayLike<number>,
  options: { batchSize?: number; maxBatches?: number } = {},
) {
  const { batchSize = 8, maxBatches = 8 } = options;
  const seqLen = model.config.nCtx;
  const site = `blocks.${layer}.mlp.hook_post`;
  const setAll =
    (value: (i: number) => number): HookSpec[1] =>
    (act) => {
      const out = zeros(act.shape, act.dtype);
      for (let i = 0; i < out.numel; i++) out.data[i] = value(i % sae.dIn);
      return out;
    };
  const conditions: Record<string, HookSpec[]> = {
    clean: [],
    sae: [spliceSae(sae, layer)],
    zero: [[site, setAll(() => 0)]],
    mean: [[site, setAll((i) => means[i] as number)]],
  };
  const loss: Record<string, number> = {};
  for (const [name, hooks] of Object.entries(conditions)) {
    let sumLoss = 0;
    let n = 0;
    noGrad(() =>
      model.hooks.scoped(hooks, () => {
        for (const batch of evalBatches(tokens, batchSize, seqLen, maxBatches)) {
          const out = model.forward(batch.inputs, {
            B: batch.batchSize,
            T: batch.seqLen,
            targets: batch.targets,
          });
          const c = batch.batchSize * batch.seqLen;
          sumLoss += (out.loss as Tensor).item() * c;
          n += c;
        }
      }),
    );
    loss[name] = sumLoss / n;
  }
  const {
    clean,
    sae: withSae,
    zero,
    mean,
  } = loss as Record<'clean' | 'sae' | 'zero' | 'mean', number>;
  return {
    clean,
    sae: withSae,
    zeroAblated: zero,
    meanAblated: mean,
    recoveredVsZero: (zero - withSae) / (zero - clean),
    recoveredVsMean: (mean - withSae) / (mean - clean),
  };
}
