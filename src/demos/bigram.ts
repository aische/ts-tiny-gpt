/**
 * Demo: a neural bigram language model.
 *
 * The model is a single V×V table W. Row a holds the logits for the token
 * that follows token a: P(next = b | current = a) = softmax(W[a])[b]. The
 * forward pass is one embedding lookup, so this is the smallest possible
 * language model built from the engine's parts (embedding, cross-entropy,
 * backward, AdamW).
 *
 * A bigram model can only learn pair statistics, so its best possible loss
 * on the training text is the empirical conditional entropy H(next | current),
 * computable directly from pair counts. Comparing the trained loss with that
 * bound shows how close gradient descent gets to the optimum.
 */
import { softmaxCrossEntropy } from '../autograd/fused';
import { backward, noGrad } from '../autograd/graph';
import { embedding } from '../autograd/ops';
import { AdamW } from '../optim/adamw';
import { constant, type LrSchedule } from '../optim/schedule';
import { type Tensor, zeros } from '../tensor/tensor';
import { Rng } from '../util/rng';

/** counts[a·V + b] = how often token b follows token a. */
export function bigramCounts(ids: ArrayLike<number>, V: number): Float64Array {
  const counts = new Float64Array(V * V);
  for (let i = 0; i + 1 < ids.length; i++) {
    const k = (ids[i] as number) * V + (ids[i + 1] as number);
    counts[k] = (counts[k] as number) + 1;
  }
  return counts;
}

/**
 * H(next | current) in nats: the average −log P(next | current) when the
 * probabilities are the counts' own frequencies. This is the lowest loss any
 * bigram model can reach on the same text.
 */
export function conditionalEntropy(counts: Float64Array, V: number): number {
  let total = 0;
  let nll = 0;
  for (let a = 0; a < V; a++) {
    let rowTotal = 0;
    for (let b = 0; b < V; b++) rowTotal += counts[a * V + b] as number;
    for (let b = 0; b < V; b++) {
      const c = counts[a * V + b] as number;
      if (c > 0) nll -= c * Math.log(c / rowTotal);
    }
    total += rowTotal;
  }
  return nll / total;
}

/** Entropy of the token frequencies in nats: the loss of predicting without any context. */
export function unigramEntropy(ids: ArrayLike<number>, V: number): number {
  const counts = new Float64Array(V);
  for (let i = 0; i < ids.length; i++)
    counts[ids[i] as number] = (counts[ids[i] as number] as number) + 1;
  let h = 0;
  for (const c of counts) if (c > 0) h -= (c / ids.length) * Math.log(c / ids.length);
  return h;
}

/**
 * Loss of a count-based bigram model on other text, with add-α smoothing so
 * pairs never seen in training get a small probability instead of zero.
 */
export function countModelLoss(
  trainCounts: Float64Array,
  evalIds: ArrayLike<number>,
  V: number,
  alpha = 0.1,
): number {
  const rowTotals = new Float64Array(V);
  for (let a = 0; a < V; a++) {
    let s = 0;
    for (let b = 0; b < V; b++) s += trainCounts[a * V + b] as number;
    rowTotals[a] = s;
  }
  let nll = 0;
  for (let i = 0; i + 1 < evalIds.length; i++) {
    const a = evalIds[i] as number;
    const b = evalIds[i + 1] as number;
    const p = ((trainCounts[a * V + b] as number) + alpha) / ((rowTotals[a] as number) + alpha * V);
    nll -= Math.log(p);
  }
  return nll / (evalIds.length - 1);
}

/** Mean next-token loss of the model on a token sequence, evaluated in chunks without a graph. */
export function bigramLoss(W: Tensor, ids: ArrayLike<number>, chunk = 4096): number {
  return noGrad(() => {
    let total = 0;
    let count = 0;
    for (let start = 0; start + 1 < ids.length; start += chunk) {
      const end = Math.min(start + chunk, ids.length - 1);
      const inputs = Array.from({ length: end - start }, (_, i) => ids[start + i] as number);
      const targets = Array.from({ length: end - start }, (_, i) => ids[start + i + 1] as number);
      total += softmaxCrossEntropy(embedding(W, inputs), targets).item() * inputs.length;
      count += inputs.length;
    }
    return total / count;
  });
}

export interface BigramTrainOptions {
  steps?: number;
  batchSize?: number;
  schedule?: LrSchedule;
  /** AdamW weight decay on the table. It pulls rare pairs' logits toward 0, much like smoothing counts. */
  weightDecay?: number;
  seed?: string;
  evalEvery?: number;
  onLog?: (entry: BigramLogEntry) => void;
}

export interface BigramLogEntry {
  step: number;
  lr: number;
  trainLoss: number;
  valLoss?: number;
}

/** Train the table W[V, V] (initialized to zeros, so the first loss is exactly ln V). */
export function trainBigram(
  trainIds: ArrayLike<number>,
  valIds: ArrayLike<number>,
  V: number,
  options: BigramTrainOptions = {},
): { W: Tensor; history: BigramLogEntry[] } {
  const {
    steps = 1000,
    batchSize = 2048,
    schedule = constant(0.1),
    weightDecay = 0,
    seed = 'bigram',
    evalEvery = 100,
    onLog,
  } = options;
  const data = new Rng(seed).fork('data');
  const W = zeros([V, V], 'f32', { requiresGrad: true, name: 'W' });
  const opt = new AdamW([W], { lr: schedule(0), weightDecay });
  const history: BigramLogEntry[] = [];
  const inputs = new Int32Array(batchSize);
  const targets = new Int32Array(batchSize);

  for (let step = 0; step < steps; step++) {
    for (let i = 0; i < batchSize; i++) {
      const pos = data.int(trainIds.length - 1);
      inputs[i] = trainIds[pos] as number;
      targets[i] = trainIds[pos + 1] as number;
    }
    opt.setLr(schedule(step));
    opt.zeroGrad();
    const loss = softmaxCrossEntropy(embedding(W, inputs), targets);
    backward(loss);
    opt.step();

    const last = step === steps - 1;
    if (step === 0 || (step + 1) % evalEvery === 0 || last) {
      const entry: BigramLogEntry = { step: step + 1, lr: opt.lr, trainLoss: loss.item() };
      entry.valLoss = bigramLoss(W, valIds);
      history.push(entry);
      onLog?.(entry);
    }
  }
  return { W, history };
}

/** Generate `length` tokens after `start` by sampling from softmax(W[current] / temperature). */
export function sampleBigram(
  W: Tensor,
  start: number,
  length: number,
  rng: Rng,
  temperature = 1,
): number[] {
  const V = W.shape[1] as number;
  const out: number[] = [];
  const probs = new Float64Array(V);
  let current = start;
  for (let n = 0; n < length; n++) {
    let max = Number.NEGATIVE_INFINITY;
    for (let b = 0; b < V; b++)
      max = Math.max(max, (W.data[current * V + b] as number) / temperature);
    for (let b = 0; b < V; b++)
      probs[b] = Math.exp((W.data[current * V + b] as number) / temperature - max);
    current = rng.choiceWeighted(probs);
    out.push(current);
  }
  return out;
}
