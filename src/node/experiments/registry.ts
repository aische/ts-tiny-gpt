/** Every experiment `pnpm exp` can run (issue 804), by name. */
import { ablation } from './ablation';
import { corpusStudy } from './corpus-study';
import type { Runner } from './framework';
import { labAblation, labSimilarity, labSteering } from './lab';
import { neuronSweep } from './neuron-sweep';
import { sae } from './sae';
import { similarity } from './similarity';
import { steering } from './steering';
import { tokenizerComparison } from './tokenizer-comparison';
import { trainingReport } from './training-report';

export const RUNNERS: Runner[] = [
  tokenizerComparison,
  trainingReport,
  neuronSweep,
  similarity,
  ablation,
  steering,
  labAblation,
  labSteering,
  labSimilarity,
  sae,
  corpusStudy,
] as unknown as Runner[];

/** Runners by experiment name, including names used by older records. */
export const REGISTRY: Record<string, Runner> = {
  ...Object.fromEntries(RUNNERS.map((r) => [r.name, r])),
  'tinyshakespeare-baseline': trainingReport as unknown as Runner, // issue 507's record
};
