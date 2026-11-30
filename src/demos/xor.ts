/**
 * Demo: a tiny MLP learns XOR.
 *
 * XOR is the classic problem a single linear layer can't solve: no straight
 * line separates {(0,1), (1,0)} from {(0,0), (1,1)}. A hidden layer with a
 * nonlinearity can. Network: 2 inputs → 8 hidden units (GELU) → 2 logits
 * (class 0 or 1), trained with softmax cross-entropy and AdamW. Every piece of
 * the numerical engine takes part: matmul, bias add, GELU, the fused loss,
 * backward, and the optimizer.
 */
import { softmaxCrossEntropy } from '../autograd/fused';
import { backward, noGrad } from '../autograd/graph';
import { add, gelu, matmul } from '../autograd/ops';
import { AdamW } from '../optim/adamw';
import { fromArray, randn, type Tensor, zeros } from '../tensor/tensor';
import { Rng } from '../util/rng';

export const XOR_INPUTS = [
  [0, 0],
  [0, 1],
  [1, 0],
  [1, 1],
] as const;
export const XOR_TARGETS = [0, 1, 1, 0] as const;

export interface XorOptions {
  steps?: number;
  lr?: number;
  hidden?: number;
  seed?: string;
  /** Called every `logEvery` steps with the step number and loss. */
  onLog?: (step: number, loss: number) => void;
  logEvery?: number;
}

export interface XorResult {
  /** Loss after every step. */
  losses: number[];
  /** Predicted probability of class 1 for each of the four inputs. */
  probabilities: number[];
  /** Fraction of the four inputs classified correctly. */
  accuracy: number;
}

export function trainXor(options: XorOptions = {}): XorResult {
  const { steps = 2000, lr = 0.05, hidden = 8, seed = 'xor', onLog, logEvery = 200 } = options;
  const rng = new Rng(seed).fork('init');
  // Xavier-style initialization: std = √(2 / (fan_in + fan_out)).
  const W1 = randn([2, hidden], rng, { std: Math.sqrt(2 / (2 + hidden)), requiresGrad: true });
  const b1 = zeros([hidden], 'f32', { requiresGrad: true });
  const W2 = randn([hidden, 2], rng, { std: Math.sqrt(2 / (hidden + 2)), requiresGrad: true });
  const b2 = zeros([2], 'f32', { requiresGrad: true });
  const X = fromArray(XOR_INPUTS.map((row) => [...row]));

  const forward = (): Tensor => add(matmul(gelu(add(matmul(X, W1), b1)), W2), b2);
  const opt = new AdamW([W1, b1, W2, b2], { lr });

  const losses: number[] = [];
  for (let step = 1; step <= steps; step++) {
    opt.zeroGrad();
    const loss = softmaxCrossEntropy(forward(), XOR_TARGETS);
    backward(loss);
    opt.step();
    losses.push(loss.item());
    if (onLog && (step % logEvery === 0 || step === 1)) onLog(step, loss.item());
  }

  const logits = noGrad(forward);
  const probabilities = XOR_TARGETS.map((_, i) => {
    const z0 = logits.get(i, 0);
    const z1 = logits.get(i, 1);
    return 1 / (1 + Math.exp(z0 - z1)); // softmax probability of class 1
  });
  const correct = probabilities.filter((p, i) => (p > 0.5 ? 1 : 0) === XOR_TARGETS[i]).length;
  return { losses, probabilities, accuracy: correct / 4 };
}
