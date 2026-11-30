/**
 * Phase 2 milestone, part 2: a neural bigram language model on Tiny Shakespeare.
 *
 *   pnpm demo:bigram [--vocab 1000] [--steps 800] [--lr 0.03] [--wd 0.1] [--seed bigram]
 *
 * Prints the loss during training next to three reference points:
 *   ln V              loss of a uniform guess (where training starts)
 *   unigram entropy   loss of predicting token frequencies, ignoring context
 *   H(next | current) the best loss any bigram model can reach on the training text
 * plus a smoothed count model on the validation text, and a generated sample.
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import {
  bigramCounts,
  conditionalEntropy,
  countModelLoss,
  sampleBigram,
  trainBigram,
  unigramEntropy,
} from '../src/demos/bigram';
import { constant } from '../src/optim/schedule';
import { trainBpe } from '../src/tokenizer/bpe-train';
import { END_OF_TEXT, Tokenizer } from '../src/tokenizer/tokenizer';
import { splitTrainVal } from '../src/training/dataset';
import { Rng } from '../src/util/rng';

const { values } = parseArgs({
  options: {
    vocab: { type: 'string', default: '1000' },
    steps: { type: 'string', default: '800' },
    lr: { type: 'string', default: '0.03' },
    wd: { type: 'string', default: '0.1' },
    seed: { type: 'string', default: 'bigram' },
  },
});

const file = join(import.meta.dirname, '..', 'data', 'raw', 'tinyshakespeare.txt');
let text: string;
try {
  text = readFileSync(file, 'utf8');
} catch {
  console.error('data/raw/tinyshakespeare.txt not found; run pnpm data:fetch first');
  process.exit(1);
}

const { train, val } = splitTrainVal(text);
const tok = new Tokenizer(
  trainBpe(train, { vocabSize: Number(values.vocab), specialTokens: [END_OF_TEXT] }),
);
const trainIds = tok.encode(train);
const valIds = tok.encode(val);
const V = tok.vocabSize;

const counts = bigramCounts(trainIds, V);
const ref = {
  uniform: Math.log(V),
  unigram: unigramEntropy(trainIds, V),
  bound: conditionalEntropy(counts, V),
  countModel: countModelLoss(counts, valIds, V, 0.1),
};
console.log(
  `Tiny Shakespeare, vocab ${V}: ${trainIds.length.toLocaleString('en')} train / ${valIds.length.toLocaleString('en')} val tokens\n`,
);
console.log('Reference points (nats per token):');
console.log(`  uniform guess, ln V                     ${ref.uniform.toFixed(3)}`);
console.log(`  unigram entropy (no context)            ${ref.unigram.toFixed(3)}`);
console.log(`  best possible bigram loss on train      ${ref.bound.toFixed(3)}`);
console.log(`  smoothed count model on val (α = 0.1)   ${ref.countModel.toFixed(3)}\n`);

const t0 = performance.now();
const { W } = trainBigram(trainIds, valIds, V, {
  steps: Number(values.steps),
  schedule: constant(Number(values.lr)),
  weightDecay: Number(values.wd),
  seed: values.seed,
  onLog: ({ step, trainLoss, valLoss }) =>
    console.log(
      `step ${String(step).padStart(5)}  train ${trainLoss.toFixed(3)}  val ${valLoss?.toFixed(3)}`,
    ),
});
console.log(`\ntrained in ${((performance.now() - t0) / 1000).toFixed(1)} s\n`);

const start = tok.encode('\n')[0] as number;
const sample = sampleBigram(W, start, 120, new Rng(values.seed).fork('sample'));
console.log('Sample (each token depends only on the one before it):');
console.log(`---\n${tok.decode(sample)}\n---`);
