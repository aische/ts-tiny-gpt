/**
 * The Experiment Lab's interactive experiments (issue 805): small, fast
 * versions of ablation, steering and similarity for one prompt or a few
 * words. Pure functions of (model, tokenizer, data tokens, config), so the
 * browser worker and the CLI (`pnpm exp rerun` of a record saved from the
 * UI) run exactly the same code and get exactly the same results.
 *
 * Results contain no timings or other run-dependent values.
 */
import { generate } from '../inference/generate';
import type { GPT } from '../model/gpt';
import type { Tokenizer } from '../tokenizer/tokenizer';
import {
  ablateHeads,
  ablateNeurons,
  compareNextToken,
  generationDiff,
  type HookSpec,
  type NextTokenComparison,
  siteMeans,
} from './ablation';
import { frequentWords, layerSweep, nearestNeighbours, sweepSites, wordTokens } from './similarity';
import { meanDifferenceDirection, randomDirection, steer } from './steering';

export type GenerationSettings = {
  maxNewTokens: number;
  temperature: number;
  topK: number;
  seed: number;
};

// --- Ablation ---

export type AblationProbeConfig = {
  prompt: string;
  layer: number;
  component: 'neurons' | 'heads';
  indices: number[];
  mode: 'zero' | 'mean';
  /** Single-token targets whose probability and rank are reported. */
  targets: string[];
  generation: GenerationSettings;
  /** Validation batches (8 × context) used for the mean activations in mean mode. */
  meanBatches: number;
};

export const ABLATION_PROBE_DEFAULTS: AblationProbeConfig = {
  prompt: 'I pray you, sir, what is the matter?\n\nBIONDELLO',
  layer: 3,
  component: 'neurons',
  indices: [264],
  mode: 'mean',
  targets: [':'],
  generation: { maxNewTokens: 60, temperature: 0.8, topK: 40, seed: 1 },
  meanBatches: 2,
};

export interface AblationProbeResult {
  site: string;
  comparison: NextTokenComparison;
  generation: ReturnType<typeof generationDiff>;
}

export function ablationProbe(
  model: GPT,
  tokenizer: Tokenizer,
  val: ArrayLike<number>,
  config: AblationProbeConfig,
): AblationProbeResult {
  const { layer, component, indices, mode } = config;
  const site =
    component === 'neurons' ? `blocks.${layer}.mlp.hook_post` : `blocks.${layer}.attn.hook_z`;
  const means =
    mode === 'mean' ? siteMeans(model, val, site, { maxBatches: config.meanBatches }) : undefined;
  const hook: HookSpec =
    component === 'neurons'
      ? ablateNeurons(layer, indices, mode, means ? { means } : {})
      : ablateHeads(layer, indices, mode, means ? { means } : {});
  const g = config.generation;
  return {
    site,
    comparison: compareNextToken(model, tokenizer, config.prompt, [hook], {
      targets: config.targets,
      k: 10,
    }),
    generation: generationDiff(model, tokenizer, config.prompt, [hook], {
      maxNewTokens: g.maxNewTokens,
      temperature: g.temperature,
      topK: g.topK,
      seed: g.seed,
      stopAtEot: false,
    }),
  };
}

// --- Steering ---

export type SteeringProbeConfig = {
  /** Residual stream after this block. */
  layer: number;
  groupA: string[];
  groupB: string[];
  /** Multiplies the mean-difference vector (negative steers towards B). */
  scale: number;
  prompt: string;
  generation: GenerationSettings;
  /** Seed of the random control direction. */
  controlSeed: string;
};

export const STEERING_PROBE_DEFAULTS: SteeringProbeConfig = {
  layer: 1,
  groupA: [
    'My love is sweet as summer breath.',
    'Thy gentle heart hath won my heart.',
    'I love thee more than words can tell.',
    'Sweet lady, my heart is thine.',
  ],
  groupB: [
    'To arms! The enemy is at the gate.',
    'Draw thy sword and fight, thou villain.',
    'The battle rages and the soldiers fall.',
    'Blood and death upon the bloody field.',
  ],
  scale: 2,
  prompt: '\n',
  generation: { maxNewTokens: 60, temperature: 0.8, topK: 40, seed: 1 },
  controlSeed: 'lab-control',
};

export interface SteeringProbeResult {
  site: string;
  norm: number;
  activationNorm: number;
  /** ‖scale · direction‖ relative to the typical activation norm at the site. */
  relativePush: number;
  /** Next-token distribution after the prompt: top 10 without, with steering and with the random control. */
  next: { base: Top[]; steered: Top[]; control: Top[] };
  generation: { base: string; steered: string; control: string };
}

interface Top {
  token: string;
  prob: number;
}

export function steeringProbe(
  model: GPT,
  tokenizer: Tokenizer,
  config: SteeringProbeConfig,
): SteeringProbeResult {
  const site = `blocks.${config.layer}.hook_resid_post`;
  const direction = meanDifferenceDirection(model, tokenizer, site, config.groupA, config.groupB);
  const control = randomDirection(direction, config.controlSeed);
  const conditions: [string, HookSpec[]][] = [
    ['base', []],
    ['steered', [steer(direction, config.scale)]],
    ['control', [steer(control, config.scale)]],
  ];
  const top = (hooks: HookSpec[]) =>
    compareNextToken(model, tokenizer, config.prompt, hooks, { k: 10 }).ablatedTop.map((t) => ({
      token: t.token,
      prob: t.ablated,
    }));
  const gen = (hooks: HookSpec[]) => {
    const g = config.generation;
    return generate(model, tokenizer, config.prompt, { ...g, hooks, stopAtEot: false }).text;
  };
  const next = Object.fromEntries(
    conditions.map(([k, h]) => [k, top(h)]),
  ) as SteeringProbeResult['next'];
  const generation = Object.fromEntries(
    conditions.map(([k, h]) => [k, gen(h)]),
  ) as SteeringProbeResult['generation'];
  return {
    site,
    norm: direction.norm,
    activationNorm: direction.activationNorm,
    relativePush: (Math.abs(config.scale) * direction.norm) / direction.activationNorm,
    next,
    generation,
  };
}

// --- Similarity ---

export type SimilarityProbeConfig = {
  pairs: [string, string][];
  contexts: string[];
  baselineWordCount: number;
  randomPairs: number;
  seed: string;
  /** Words whose nearest embedding neighbours are listed (single tokens only). */
  neighbours: string[];
};

export const SIMILARITY_PROBE_DEFAULTS: SimilarityProbeConfig = {
  pairs: [
    ['king', 'queen'],
    ['father', 'mother'],
    ['day', 'night'],
    ['queen', 'sword'],
  ],
  contexts: ['I saw the {w} today.', 'O, the {w}!', 'What is the {w}?'],
  baselineWordCount: 100,
  randomPairs: 200,
  seed: 'lab-similarity',
  neighbours: ['king', 'love'],
};

export function similarityProbe(
  model: GPT,
  tokenizer: Tokenizer,
  train: ArrayLike<number>,
  config: SimilarityProbeConfig,
) {
  const exclude = new Set(config.pairs.flat());
  const baselineWords = frequentWords(train, tokenizer, config.baselineWordCount, exclude);
  if (baselineWords.length < 2)
    throw new RangeError(
      `the training text has only ${baselineWords.length} frequent single-token words besides the pairs; the baseline needs at least 2`,
    );
  const sweep = layerSweep(model, tokenizer, {
    related: config.pairs,
    controls: [],
    baselineWords,
    contexts: config.contexts,
    randomPairs: config.randomPairs,
    seed: config.seed,
  });
  const words = Object.fromEntries(
    Object.entries(sweep.words)
      .filter(([w]) => exclude.has(w))
      .map(([w, t]) => [w, { tokens: t.strings, multiToken: t.multiToken }]),
  );
  const neighbours = config.neighbours.map((word) => {
    const t = wordTokens(tokenizer, word);
    return {
      word,
      multiToken: t.multiToken,
      neighbours: t.multiToken
        ? []
        : nearestNeighbours(model, t.ids[0] as number, 10).map((n) => ({
            token: tokenizer.decode([n.id]),
            cosine: n.cosine,
          })),
    };
  });
  return {
    sites: sweepSites(model),
    baseline: sweep.baseline,
    centeredBaseline: sweep.centeredBaseline,
    pairs: sweep.pairs.map(({ a, b, raw, centered, z, percentile }) => ({
      a,
      b,
      raw,
      centered,
      z,
      percentile,
    })),
    words,
    neighbours,
  };
}

export type SimilarityProbeResult = ReturnType<typeof similarityProbe>;

/** The Lab's experiments by record name, as both the UI and `pnpm exp` know them. */
export const LAB_EXPERIMENTS = ['lab-ablation', 'lab-steering', 'lab-similarity'] as const;
export type LabExperiment = (typeof LAB_EXPERIMENTS)[number];
