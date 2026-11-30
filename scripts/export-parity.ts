/**
 * Export a model, its inputs, and our forward/backward results for the
 * PyTorch parity check (issue 404; tools/parity.py does the comparison).
 *
 *   pnpm parity:export [--config tiny|default] [--dtype f32|f64] [--weight-scale 1] [--out data/parity]
 *   python3 tools/parity.py data/parity
 *
 * Writes <out>/weights.safetensors (the parameters) and
 * <out>/expected.safetensors (logits, loss, and grad.<name> for every
 * parameter). Config, B, T, ids and targets are stored as JSON metadata.
 */
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { backward } from '../src/autograd/graph';
import { DEFAULT_CONFIG, type ModelConfig, TEST_TINY_CONFIG } from '../src/model/config';
import { GPT } from '../src/model/gpt';
import { saveSafetensors } from '../src/node/fs-safetensors';
import type { DType, Tensor } from '../src/tensor/tensor';
import { Rng } from '../src/util/rng';

const { values } = parseArgs({
  options: {
    config: { type: 'string', default: 'tiny' },
    dtype: { type: 'string', default: 'f32' },
    'weight-scale': { type: 'string', default: '1' },
    out: { type: 'string', default: join(import.meta.dirname, '..', 'data', 'parity') },
  },
});

const configs: Record<string, { config: ModelConfig; B: number; T: number }> = {
  tiny: { config: TEST_TINY_CONFIG, B: 2, T: 12 },
  default: { config: DEFAULT_CONFIG, B: 2, T: 128 },
};
const choice = configs[values.config];
if (!choice || (values.dtype !== 'f32' && values.dtype !== 'f64')) {
  console.error(
    'Usage: pnpm parity:export [--config tiny|default] [--dtype f32|f64] [--weight-scale k]',
  );
  process.exit(1);
}
const { config, B, T } = choice;
const dtype = values.dtype as DType;
const weightScale = Number(values['weight-scale']);

const model = new GPT(config, { seed: 'parity', dtype });
// Optionally enlarge every weight and bias (not the LayerNorm scales), so attention
// patterns are far from uniform and GELU far from linear: a harder test.
for (const [name, p] of model.namedParameters()) {
  if (name.endsWith('.g')) continue;
  for (let i = 0; i < p.numel; i++) p.data[i] = (p.data[i] as number) * weightScale;
}

const rng = new Rng('parity-data');
const ids = Array.from({ length: B * T }, () => rng.int(config.vocabSize));
const targets = Array.from({ length: B * T }, () => rng.int(config.vocabSize));
const { logits, loss } = model.forward(ids, { B, T, targets });
backward(loss as Tensor);

const expected: Record<string, Tensor> = { logits, loss: loss as Tensor };
for (const [name, p] of model.namedParameters()) {
  if (!p.grad) throw new Error(`no gradient for ${name}`);
  expected[`grad.${name}`] = p.grad;
}
const metadata = {
  config: JSON.stringify(config),
  B: String(B),
  T: String(T),
  ids: JSON.stringify(ids),
  targets: JSON.stringify(targets),
  weightScale: String(weightScale),
};
await saveSafetensors(join(values.out, 'weights.safetensors'), model.stateDict(), metadata);
await saveSafetensors(join(values.out, 'expected.safetensors'), expected, metadata);
console.log(
  `Exported ${values.config} (${model.paramCount().toLocaleString('en')} params, ${dtype}, weights ×${weightScale}), ` +
    `B=${B} T=${T}, loss ${(loss as Tensor).item().toFixed(6)} → ${values.out}`,
);
