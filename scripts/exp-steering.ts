/**
 * Experiment (issue 803, spec §9.6): can a "love − war" direction in the
 * residual stream change what the model writes?
 *
 *   pnpm exp:steering [--ckpt checkpoints/shakespeare-baseline/step-002250]
 *
 * Writes experiments/steering/<run-id>/ {manifest.json, results.json, report.md,
 * direction.json, direction.safetensors}. Every steered result is paired with
 * a random direction of the same norm (the control), and the loss on neutral
 * validation text shows when a push starts to break the model.
 */
import { execFileSync } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { join, relative, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { generate } from '../src/inference/generate';
import { type HookSpec, meanLoss } from '../src/interp/ablation';
import {
  type Direction,
  encodeDirection,
  meanDifferenceDirection,
  nextTokenMass,
  randomDirection,
  steer,
} from '../src/interp/steering';
import { modelFromCheckpoint } from '../src/io/checkpoint';
import { loadCheckpoint } from '../src/node/fs-checkpoint';
import { loadDataset, sha256 } from '../src/node/fs-dataset';
import { writeFileAtomic } from '../src/node/fs-io';
import { createWorkerBackend } from '../src/node/matmul-workers';
import { setBackend } from '../src/tensor/backend';

const ROOT = join(import.meta.dirname, '..');
const { values } = parseArgs({
  options: { ckpt: { type: 'string', default: 'checkpoints/shakespeare-baseline/step-002250' } },
});

// Two groups of short lines written for this experiment (in the corpus's style, not quoted from it).
const LOVE = [
  'My love is sweet as summer breath.',
  'Thy gentle heart hath won my heart.',
  'O fair beloved, kiss me once again.',
  'Her eyes are bright with tender love.',
  'I love thee more than words can tell.',
  'Sweet lady, my heart is thine.',
  'Come, gentle love, and rest with me.',
  'His love for her was true and fair.',
  'With kisses sweet I woo thee, love.',
  'My dearest love, be kind to me.',
  'Fair maid, thy beauty steals my heart.',
  'Love sighs and sings of her delight.',
];
const WAR = [
  'To arms! The enemy is at the gate.',
  'Draw thy sword and fight, thou villain.',
  'The battle rages and the soldiers fall.',
  'Blood and death upon the bloody field.',
  'Our army marches to the war at dawn.',
  'Strike him down with sword and spear.',
  'The drums of war call every soldier forth.',
  'He fell in battle, slain by his foe.',
  'Let slaughter rule this cruel day.',
  'The soldiers fight with fury and with fire.',
  'Arm, arm! the foe comes on apace.',
  'With fire and sword we shall destroy them.',
];
const LOVE_WORDS = [
  ' love',
  ' sweet',
  ' heart',
  ' fair',
  ' gentle',
  ' kiss',
  ' beauty',
  ' lady',
  ' dear',
];
const WAR_WORDS = [
  ' sword',
  ' blood',
  ' war',
  ' death',
  ' battle',
  ' soldiers',
  ' enemy',
  ' fight',
  ' foe',
  ' arms',
];
const PROMPTS = [
  'And then he spoke of',
  'I tell thee, sir, the',
  'What news? The',
  'O, my',
  'Now let us speak of',
  'Thou art a',
  'She said that',
  'Here comes the',
];
const SCALES = [0, 0.5, 1, 2, 4, 8];
const GEN = {
  prompt: '\n',
  maxNewTokens: 60,
  temperature: 0.8,
  topK: 40,
  seeds: [1, 2, 3, 4, 5, 6],
};

const ckpt = await loadCheckpoint(resolve(values.ckpt), { optimizer: false });
const model = modelFromCheckpoint(ckpt);
const dataDir = join(ROOT, ckpt.meta.data?.dir ?? '');
const dataset = await loadDataset(dataDir);
const { tokenizer } = dataset;
const backend = await createWorkerBackend();
setBackend(backend);
const t0 = performance.now();
const log = (s: string) => console.log(`[${((performance.now() - t0) / 1000).toFixed(0)} s] ${s}`);
const single = (words: string[]) => words.filter((w) => tokenizer.encode(w).length === 1);
const loveWords = single(LOVE_WORDS);
const warWords = single(WAR_WORDS);
const neutral = dataset.val; // loss on neutral text: the first 1,024 validation tokens
const LOSS = { batchSize: 8, maxBatches: 1 };
const baseLoss = meanLoss(model, neutral, [], LOSS).loss;
const mass = (hooks: HookSpec[]) => ({
  love: nextTokenMass(model, tokenizer, PROMPTS, loveWords, hooks),
  war: nextTokenMass(model, tokenizer, PROMPTS, warWords, hooks),
});
const base = mass([]);

// --- Directions at the residual stream after each block, scale sweep with controls ---
const layers = Array.from({ length: model.config.nLayer }, (_, l) => l);
const directions: Record<number, Direction> = {};
const sweep = layers.map((l) => {
  log(`layer ${l}…`);
  const site = `blocks.${l}.hook_resid_post`;
  const dir = meanDifferenceDirection(model, tokenizer, site, LOVE, WAR, {
    label: `love − war after block ${l}`,
  });
  directions[l] = dir;
  const control = randomDirection(dir, `random-${l}`);
  return {
    layer: l,
    site,
    norm: dir.norm,
    activationNorm: dir.activationNorm,
    rows: SCALES.map((scale) => {
      const s = [steer(dir, scale)];
      const r = [steer(control, scale)];
      return {
        scale,
        relativePush: (scale * dir.norm) / dir.activationNorm,
        steered: { ...mass(s), loss: meanLoss(model, neutral, s, LOSS).loss - baseLoss },
        random: { ...mass(r), loss: meanLoss(model, neutral, r, LOSS).loss - baseLoss },
      };
    }),
  };
});

// --- Generation at the layer with the largest love-minus-war shift (scale 4) ---
const shift = (row: { love: number; war: number }) => row.love - row.war - (base.love - base.war);
const best = [...sweep].sort(
  (a, b) =>
    shift((b.rows[4] as (typeof b.rows)[number]).steered) -
    shift((a.rows[4] as (typeof a.rows)[number]).steered),
)[0] as (typeof sweep)[number];
log(`generation at layer ${best.layer}…`);
const dir = directions[best.layer] as Direction;
const control = randomDirection(dir, `random-${best.layer}`);
const countWords = (text: string, words: string[]) => {
  const ids = tokenizer.encode(text);
  const set = new Set(words.map((w) => tokenizer.encode(w)[0] as number));
  return ids.filter((id) => set.has(id)).length;
};
const genCounts = (hooks: HookSpec[]) => {
  let loveN = 0;
  let warN = 0;
  let tokens = 0;
  const texts: string[] = [];
  for (const seed of GEN.seeds) {
    const g = generate(model, tokenizer, GEN.prompt, { ...GEN, seed, hooks, stopAtEot: false });
    loveN += countWords(g.text, loveWords);
    warN += countWords(g.text, warWords);
    tokens += g.ids.length;
    texts.push(g.text);
  }
  return {
    lovePer1000: (1000 * loveN) / tokens,
    warPer1000: (1000 * warN) / tokens,
    tokens,
    sample: texts[0] as string,
  };
};
const generation = [
  { condition: 'no steering', ...genCounts([]) },
  ...[2, 4, 8].flatMap((scale) => [
    { condition: `toward love, scale ${scale}`, ...genCounts([steer(dir, scale)]) },
    { condition: `toward war, scale ${scale}`, ...genCounts([steer(dir, -scale)]) },
    { condition: `random, scale ${scale}`, ...genCounts([steer(control, scale)]) },
  ]),
];
await backend.close();
const seconds = (performance.now() - t0) / 1000;

// --- Record ---
const runId = new Date().toISOString().replace(/:/g, '-').replace(/\..*$/, '');
const outDir = join(ROOT, 'experiments', 'steering', runId);
const git = (...args: string[]) => {
  try {
    return execFileSync('git', args, { cwd: ROOT, encoding: 'utf8' }).trim();
  } catch {
    return null;
  }
};
const manifest = {
  experiment: 'steering',
  runId,
  createdAt: new Date().toISOString(),
  git: {
    sha: git('rev-parse', 'HEAD'),
    dirty: (git('status', '--porcelain', '--untracked-files=no') ?? '') !== '',
  },
  command: `pnpm exp:steering ${process.argv.slice(2).join(' ')}`.trim(),
  checkpoint: relative(ROOT, ckpt.dir),
  modelSha256: sha256(await readFile(join(ckpt.dir, 'model.safetensors'))),
  data: { dir: relative(ROOT, dataDir), manifestHash: dataset.manifestHash },
  config: {
    love: LOVE,
    war: WAR,
    loveWords,
    warWords,
    prompts: PROMPTS,
    scales: SCALES,
    generation: GEN,
    lossTokens: 'first 1,024 validation tokens',
  },
};
const results = {
  seconds: Number(seconds.toFixed(1)),
  baseLoss,
  baseMass: base,
  sweep,
  generationLayer: best.layer,
  generation,
};
const pct = (v: number) => `${(100 * v).toFixed(2)}%`;
const signed = (v: number, d = 3) => `${v >= 0 ? '+' : ''}${v.toFixed(d)}`;
const table = (head: string[], rows: string[][]) =>
  [
    `| ${head.join(' | ')} |`,
    `|${head.map(() => '---').join('|')}|`,
    ...rows.map((r) => `| ${r.join(' | ')} |`),
  ].join('\n');
const report = `# Activation steering: love − war (issue 803)

Checkpoint \`${manifest.checkpoint}\`, record \`${runId}\`. Generated by \`${manifest.command}\` (${results.seconds} s).

**Method.**
- **Direction:** the mean residual stream after a block on ${LOVE.length} love lines minus that on ${WAR.length} war lines, written for this experiment and averaged over positions.
- **Steering:** adds *scale* × direction at every position. "Push" is the added vector's norm relative to the typical residual-stream norm there.
- **Control:** every row also shows a **random direction with the same norm**.
- **Next-token mass:** the probability that the next token is one of the love words (${loveWords.map((w) => `"${w.trim()}"`).join(', ')}) or the war words (${warWords.map((w) => `"${w.trim()}"`).join(', ')}), averaged over ${PROMPTS.length} neutral prompts.
- **Loss Δ:** the change of loss on 1,024 neutral validation tokens (baseline ${baseLoss.toFixed(3)}). A large increase means the push is breaking the model.

Without steering: love mass ${pct(base.love)}, war mass ${pct(base.war)}.

${sweep
  .map(
    (s) => `## After block ${s.layer}

Direction norm ${s.norm.toFixed(2)}; typical activation norm ${s.activationNorm.toFixed(2)}.

${table(
  [
    'scale',
    'push',
    'love mass',
    'war mass',
    'loss Δ',
    'random: love',
    'random: war',
    'random: loss Δ',
  ],
  s.rows.map((r) => [
    String(r.scale),
    r.relativePush.toFixed(2),
    pct(r.steered.love),
    pct(r.steered.war),
    signed(r.steered.loss),
    pct(r.random.love),
    pct(r.random.war),
    signed(r.random.loss),
  ]),
)}`,
  )
  .join('\n\n')}

## Generated text (after block ${best.layer})

Prompt "\\n", ${GEN.seeds.length} seeds × ${GEN.maxNewTokens} tokens, temperature ${GEN.temperature}, top-k ${GEN.topK}. Occurrences of the love and war words per 1,000 generated tokens:

${table(
  ['condition', 'love words / 1,000', 'war words / 1,000'],
  generation.map((g) => [g.condition, g.lovePer1000.toFixed(1), g.warPer1000.toFixed(1)]),
)}

Samples (seed 1):

${generation
  .filter((g) => /no steering|scale 4/.test(g.condition))
  .map((g) => `**${g.condition}**\n\n\`\`\`text\n${g.sample}\n\`\`\``)
  .join('\n\n')}

## Observations

(Written after reading the tables; see the issue.)
`;
const json = (v: unknown) => `${JSON.stringify(v, null, 2)}\n`;
const dirFiles = encodeDirection(dir);
await writeFileAtomic(join(outDir, 'manifest.json'), json(manifest));
await writeFileAtomic(join(outDir, 'results.json'), json(results));
await writeFileAtomic(join(outDir, 'report.md'), report);
await writeFileAtomic(join(outDir, 'direction.json'), dirFiles['direction.json']);
await writeFileAtomic(join(outDir, 'direction.safetensors'), dirFiles['direction.safetensors']);
log(`done → ${relative(ROOT, outDir)}/`);
