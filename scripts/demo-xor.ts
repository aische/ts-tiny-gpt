/**
 * Phase 2 milestone, part 1: a 2→8→2 MLP learns XOR.
 *
 *   pnpm demo:xor [--steps 2000] [--lr 0.05] [--seed xor]
 */
import { parseArgs } from 'node:util';
import { trainXor, XOR_INPUTS, XOR_TARGETS } from '../src/demos/xor';

const { values } = parseArgs({
  options: {
    steps: { type: 'string', default: '2000' },
    lr: { type: 'string', default: '0.05' },
    seed: { type: 'string', default: 'xor' },
  },
});

const t0 = performance.now();
const result = trainXor({
  steps: Number(values.steps),
  lr: Number(values.lr),
  seed: values.seed,
  onLog: (step, loss) =>
    console.log(`step ${String(step).padStart(5)}  loss ${loss.toExponential(3)}`),
});
const ms = performance.now() - t0;

console.log(`\n x1 x2 | target | P(1)`);
XOR_INPUTS.forEach(([a, b], i) => {
  console.log(
    `  ${a}  ${b} |   ${XOR_TARGETS[i]}    | ${(result.probabilities[i] as number).toFixed(4)}`,
  );
});
const firstBelow = result.losses.findIndex((l) => l < 0.01) + 1;
console.log(
  `\naccuracy ${result.accuracy * 100}%, final loss ${result.losses.at(-1)?.toExponential(2)}, ` +
    `loss < 0.01 from step ${firstBelow || 'never'}, ${ms.toFixed(0)} ms`,
);
