/**
 * The Experiment Lab's experiments as `pnpm exp` runners (issue 805), and
 * saving a result computed in the browser as a record.
 *
 * The UI runs the pure functions of src/interp/lab.ts in its model worker;
 * these runners call the same functions, so a record saved from the UI can
 * be rerun with `pnpm exp rerun` and must give identical results.
 */
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { join, relative, resolve } from 'node:path';
import type { ExperimentManifest } from '../../interp/experiment';
import { browserEngine, NUMERICS, type Numerics, toJson } from '../../interp/experiment';
import {
  ABLATION_PROBE_DEFAULTS,
  type AblationProbeConfig,
  type AblationProbeResult,
  ablationProbe,
  LAB_EXPERIMENTS,
  type LabExperiment,
  SIMILARITY_PROBE_DEFAULTS,
  type SimilarityProbeConfig,
  type SimilarityProbeResult,
  STEERING_PROBE_DEFAULTS,
  type SteeringProbeConfig,
  type SteeringProbeResult,
  similarityProbe,
  steeringProbe,
} from '../../interp/lab';
import type { CheckpointMeta } from '../../io/checkpoint';
import { sha256 } from '../fs-dataset';
import { writeFileAtomic } from '../fs-io';
import type { ExperimentContext, Runner } from './framework';
import { buildManifest } from './manifest';

const DEFAULT_CHECKPOINT = 'checkpoints/shakespeare-baseline/step-002250';

const loaded = (ctx: ExperimentContext) => {
  const ckpt = ctx.checkpoint as NonNullable<ExperimentContext['checkpoint']>;
  const tokenizer = ckpt.tokenizer ?? ctx.dataset?.data.tokenizer;
  if (!tokenizer) throw new Error(`${ckpt.ref.path} has no tokenizer`);
  return { model: ckpt.model, tokenizer };
};

// --- Reports ---

const pct = (v: number) => `${(100 * v).toFixed(2)}%`;
const show = (s: string) => JSON.stringify(s).slice(1, -1);
const table = (head: string[], rows: string[][]) =>
  [
    `| ${head.join(' | ')} |`,
    `|${head.map(() => '---').join('|')}|`,
    ...rows.map((r) => `| ${r.join(' | ')} |`),
  ].join('\n');
const quote = (text: string) =>
  text
    .split('\n')
    .map((l) => `> ${l}`)
    .join('\n');

function header(m: ExperimentManifest, title: string): string {
  return [
    `# ${title}`,
    '',
    `Saved from the Experiment Lab (${m.createdAt}). Checkpoint \`${m.checkpoint?.path}\` (step ${m.checkpoint?.step ?? '?'}). Rerun and check with \`pnpm exp rerun experiments/${m.experiment}/${m.runId}\`.`,
    '',
    '## Configuration',
    '',
    '```json',
    toJson(m.config).trim(),
    '```',
    '',
  ].join('\n');
}

export function ablationReport(m: ExperimentManifest, r: AblationProbeResult): string {
  const c = m.config as AblationProbeConfig;
  const what = `${c.component === 'neurons' ? 'neuron' : 'head'}${c.indices.length > 1 ? 's' : ''} ${c.indices.join(', ')} of layer ${c.layer}`;
  const cmp = r.comparison;
  return [
    header(m, `Ablation: ${what} (${c.mode})`),
    `## Next token after the prompt`,
    '',
    `KL(base ‖ ablated) = ${cmp.kl.toFixed(4)} nats; the most likely token ${cmp.argmaxChanged ? 'changed' : 'did not change'}.`,
    '',
    ...(cmp.targets.length
      ? [
          table(
            ['target', 'p base', 'p ablated', 'rank base', 'rank ablated'],
            cmp.targets.map((t) => [
              `\`${show(t.token)}\``,
              pct(t.base),
              pct(t.ablated),
              String(t.rankBase),
              String(t.rankAblated),
            ]),
          ),
          '',
        ]
      : []),
    table(
      ['token', 'p base', 'p ablated'],
      cmp.biggestChanges.map((t) => [`\`${show(t.token)}\``, pct(t.base), pct(t.ablated)]),
    ),
    '',
    `## Generation (seed ${c.generation.seed})`,
    '',
    `The first ${r.generation.sameTokens} of ${r.generation.total} tokens are the same.`,
    '',
    '**Without ablation**',
    '',
    quote(c.prompt + r.generation.base),
    '',
    '**With ablation**',
    '',
    quote(c.prompt + r.generation.ablated),
    '',
  ].join('\n');
}

export function steeringReport(m: ExperimentManifest, r: SteeringProbeResult): string {
  const c = m.config as SteeringProbeConfig;
  const rows = Array.from({ length: 10 }, (_, i) =>
    (['base', 'steered', 'control'] as const).map((k) => {
      const t = r.next[k][i];
      return t ? `\`${show(t.token)}\` ${pct(t.prob)}` : '';
    }),
  );
  return [
    header(m, `Steering after block ${c.layer}, scale ${c.scale}`),
    `Direction: mean of ${c.groupA.length} texts (A) − mean of ${c.groupB.length} texts (B) at \`${r.site}\`; norm ${r.norm.toFixed(3)}, ${(100 * r.relativePush).toFixed(0)}% of the typical activation norm (${r.activationNorm.toFixed(2)}) at this scale. The control is a random direction of the same norm.`,
    '',
    '## Next token after the prompt',
    '',
    table(['no steering', 'steered', 'random control'], rows),
    '',
    `## Generation (seed ${c.generation.seed})`,
    '',
    ...(['base', 'steered', 'control'] as const).flatMap((k) => [
      `**${{ base: 'No steering', steered: 'Steered', control: 'Random control' }[k]}**`,
      '',
      quote(c.prompt + r.generation[k]),
      '',
    ]),
  ].join('\n');
}

export function similarityReport(m: ExperimentManifest, r: SimilarityProbeResult): string {
  const short = (site: string) => site.replace('blocks.', 'L').replace('.hook_resid_post', '');
  return [
    header(m, 'Word similarity across layers'),
    'Cosine similarity of each pair (mean over the contexts), mean-centred, and its z-score against random pairs of frequent words at the same site.',
    '',
    table(
      ['pair', ...r.sites.map(short)],
      r.pairs.map((p) => [
        `${p.a} / ${p.b}`,
        ...r.sites.map(
          (_, i) => `${(p.centered[i] as number).toFixed(2)} (z ${(p.z[i] as number).toFixed(1)})`,
        ),
      ]),
    ),
    '',
    `Random-pair baseline (raw cosine): ${r.sites.map((s, i) => `${short(s)} ${(r.baseline[i]?.mean ?? 0).toFixed(2)}`).join(', ')}.`,
    '',
    ...r.neighbours.flatMap((n) => [
      `**Nearest embedding neighbours of "${n.word}"**: ${n.multiToken ? '(several tokens: not shown)' : n.neighbours.map((x) => `\`${show(x.token)}\` ${x.cosine.toFixed(2)}`).join(', ')}`,
      '',
    ]),
  ].join('\n');
}

// --- Runners ---

export const labAblation: Runner<AblationProbeConfig> = {
  name: 'lab-ablation',
  description: 'Experiment Lab: ablate neurons or heads on one prompt (issue 805)',
  needs: { checkpoint: true, dataset: 'prepared' },
  defaultCheckpoint: DEFAULT_CHECKPOINT,
  defaults: ABLATION_PROBE_DEFAULTS,
  volatile: [],
  async run(ctx, config) {
    const { model, tokenizer } = loaded(ctx);
    const val = (ctx.dataset as NonNullable<ExperimentContext['dataset']>).data.val;
    const results = ablationProbe(model, tokenizer, val, config);
    return { results, report: (m) => ablationReport(m, results) };
  },
};

export const labSteering: Runner<SteeringProbeConfig> = {
  name: 'lab-steering',
  description:
    'Experiment Lab: steer with a mean-difference direction, with a random control (805)',
  needs: { checkpoint: true, dataset: 'none' },
  defaultCheckpoint: DEFAULT_CHECKPOINT,
  defaults: STEERING_PROBE_DEFAULTS,
  volatile: [],
  async run(ctx, config) {
    const { model, tokenizer } = loaded(ctx);
    const results = steeringProbe(model, tokenizer, config);
    return { results, report: (m) => steeringReport(m, results) };
  },
};

export const labSimilarity: Runner<SimilarityProbeConfig> = {
  name: 'lab-similarity',
  description: 'Experiment Lab: similarity of word pairs at every layer (805)',
  needs: { checkpoint: true, dataset: 'prepared' },
  defaultCheckpoint: DEFAULT_CHECKPOINT,
  defaults: SIMILARITY_PROBE_DEFAULTS,
  volatile: [],
  async run(ctx, config) {
    const { model, tokenizer } = loaded(ctx);
    const train = (ctx.dataset as NonNullable<ExperimentContext['dataset']>).data.train;
    const results = similarityProbe(model, tokenizer, train, config);
    return { results, report: (m) => similarityReport(m, results) };
  },
};

export const LAB_RUNNERS = [labAblation, labSteering, labSimilarity] as const;

// --- Saving from the UI ---

export class SaveError extends Error {
  override name = 'SaveError';
  constructor(
    message: string,
    readonly status = 400,
  ) {
    super(message);
  }
}

export interface SaveRequest {
  experiment: string;
  /** The matmul numerics the browser computed with (default 'cpu'; the lab worker uses 'wasm-simd'). */
  backend?: string;
  /** "<run>/<checkpoint>", as the lab API names checkpoints. */
  checkpoint: string;
  config: Record<string, unknown>;
  results: unknown;
}

const NAME = /^[A-Za-z0-9_-][A-Za-z0-9._-]*$/;

/** Same keys and the same kinds of value as the defaults, recursively (arrays: any length). */
function checkShape(value: unknown, reference: unknown, path: string): void {
  const kind = (v: unknown) => (Array.isArray(v) ? 'array' : v === null ? 'null' : typeof v);
  if (kind(value) !== kind(reference))
    throw new SaveError(`config.${path}: expected ${kind(reference)}, got ${kind(value)}`);
  if (Array.isArray(reference)) {
    const item = reference[0];
    if (item !== undefined)
      (value as unknown[]).forEach((v, i) => {
        checkShape(v, item, `${path}[${i}]`);
      });
  } else if (kind(reference) === 'object') {
    const ref = reference as Record<string, unknown>;
    const val = value as Record<string, unknown>;
    for (const k of Object.keys(val))
      if (!(k in ref)) throw new SaveError(`config.${path ? `${path}.` : ''}${k}: unknown key`);
    for (const k of Object.keys(ref))
      if (!(k in val)) throw new SaveError(`config.${path ? `${path}.` : ''}${k}: missing`);
    for (const k of Object.keys(ref)) checkShape(val[k], ref[k], path ? `${path}.${k}` : k);
  }
}

/**
 * Write a record for a result the Experiment Lab computed in the browser.
 * The server fills in everything it can check itself: the checkpoint's
 * hash and step, the dataset and its hash, the code version and the run id.
 * Only the Lab's experiments can be saved, and nothing is ever overwritten.
 * Returns the record directory relative to the project root.
 */
export async function saveLabRecord(
  root: string,
  request: SaveRequest,
  options: { now?: Date; userAgent?: string } = {},
): Promise<string> {
  const { now = new Date(), userAgent = '' } = options;
  const { experiment, checkpoint, config, results, backend = 'cpu' } = request;
  if (!(NUMERICS as readonly string[]).includes(backend))
    throw new SaveError(`backend must be one of ${NUMERICS.join(', ')}`);
  if (!(LAB_EXPERIMENTS as readonly string[]).includes(experiment))
    throw new SaveError(`only the Lab's experiments can be saved (${LAB_EXPERIMENTS.join(', ')})`);
  const runner = LAB_RUNNERS.find((r) => r.name === experiment) as Runner;
  const parts = typeof checkpoint === 'string' ? checkpoint.split('/') : [];
  if (parts.length !== 2 || !parts.every((p) => NAME.test(p)))
    throw new SaveError('checkpoint must be "<run>/<checkpoint>"');
  checkShape(config, runner.defaults, '');
  if (results === null || typeof results !== 'object') throw new SaveError('results missing');

  const ckptDir = join(root, 'checkpoints', ...parts);
  if (!existsSync(join(ckptDir, 'model.safetensors')))
    throw new SaveError(`checkpoint ${checkpoint} not found`, 404);
  const meta = JSON.parse(await readFile(join(ckptDir, 'meta.json'), 'utf8')) as CheckpointMeta;
  const ckptRef = {
    path: relative(root, ckptDir),
    step: meta.training?.step ?? null,
    modelSha256: sha256(await readFile(join(ckptDir, 'model.safetensors'))),
  };
  let dataset: { dir: string; manifestHash: string } | undefined;
  if (runner.needs.dataset === 'prepared') {
    const dir = meta.data?.dir;
    if (!dir) throw new SaveError(`${checkpoint} does not name its dataset`);
    const abs = resolve(root, dir);
    if (!existsSync(join(abs, 'manifest.json')))
      throw new SaveError(`dataset ${dir} not found`, 404);
    dataset = {
      dir: relative(root, abs),
      manifestHash: sha256(await readFile(join(abs, 'manifest.json'), 'utf8')),
    };
  }

  const manifest = buildManifest(root, {
    experiment,
    createdAt: now,
    command: `Experiment Lab (pnpm lab): ${experiment}`,
    environment: {
      runtime: 'browser',
      engine: browserEngine(userAgent),
      backend: backend as Numerics,
    },
    checkpoint: ckptRef,
    ...(dataset ? { dataset } : {}),
    config,
  });
  const dir = join(root, 'experiments', experiment, manifest.runId);
  if (existsSync(dir)) throw new SaveError(`record ${manifest.runId} already exists`, 409);
  const report = {
    ablation: ablationReport,
    steering: steeringReport,
    similarity: similarityReport,
  }[experiment.slice('lab-'.length) as 'ablation' | 'steering' | 'similarity'] as (
    m: ExperimentManifest,
    r: unknown,
  ) => string;
  let reportText: string;
  try {
    reportText = report(manifest, results);
  } catch {
    throw new SaveError(`results do not have the form of a ${experiment} result`);
  }
  await writeFileAtomic(join(dir, 'manifest.json'), toJson(manifest));
  await writeFileAtomic(join(dir, 'results.json'), toJson(results));
  await writeFileAtomic(join(dir, 'report.md'), reportText);
  return relative(root, dir);
}

export type { LabExperiment };
