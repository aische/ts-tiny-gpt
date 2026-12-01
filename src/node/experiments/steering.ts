/**
 * Activation steering with a love − war direction (issue 803, spec §9.6).
 * Every steered result is paired with a random direction of the same norm,
 * and the loss on neutral validation text shows when a push starts to break
 * the model. The direction itself is saved with the record.
 */
import { generate } from '../../inference/generate';
import { type HookSpec, meanLoss } from '../../interp/ablation';
import {
  type Direction,
  encodeDirection,
  meanDifferenceDirection,
  nextTokenMass,
  randomDirection,
  steer,
} from '../../interp/steering';
import type { ExperimentContext, Runner } from './framework';

const defaults = {
  /** Lines written for this experiment (in the corpus's style, not quoted from it). */
  love: [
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
  ],
  war: [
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
  ],
  /** Candidate target words; those that are single tokens are used. */
  loveWords: [
    ' love',
    ' sweet',
    ' heart',
    ' fair',
    ' gentle',
    ' kiss',
    ' beauty',
    ' lady',
    ' dear',
  ],
  warWords: [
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
  ],
  prompts: [
    'And then he spoke of',
    'I tell thee, sir, the',
    'What news? The',
    'O, my',
    'Now let us speak of',
    'Thou art a',
    'She said that',
    'Here comes the',
  ],
  scales: [0, 0.5, 1, 2, 4, 8],
  generation: {
    prompt: '\n',
    maxNewTokens: 60,
    temperature: 0.8,
    topK: 40,
    seeds: [1, 2, 3, 4, 5, 6],
  },
};
type Config = typeof defaults;

const pct = (v: number) => `${(100 * v).toFixed(2)}%`;
const signed = (v: number, d = 3) => `${v >= 0 ? '+' : ''}${v.toFixed(d)}`;
const table = (head: string[], rows: string[][]) =>
  [
    `| ${head.join(' | ')} |`,
    `|${head.map(() => '---').join('|')}|`,
    ...rows.map((r) => `| ${r.join(' | ')} |`),
  ].join('\n');

async function run(ctx: ExperimentContext, config: Config) {
  const { model } = ctx.checkpoint as NonNullable<ExperimentContext['checkpoint']>;
  const dataset = (ctx.dataset as NonNullable<ExperimentContext['dataset']>).data;
  const { tokenizer } = dataset;
  const t0 = performance.now();
  const GEN = config.generation;
  const single = (words: string[]) => words.filter((w) => tokenizer.encode(w).length === 1);
  const loveWords = single(config.loveWords);
  const warWords = single(config.warWords);
  const neutral = dataset.val; // loss on neutral text: the first 1,024 validation tokens
  const LOSS = { batchSize: 8, maxBatches: 1 };
  const baseLoss = meanLoss(model, neutral, [], LOSS).loss;
  const mass = (hooks: HookSpec[]) => ({
    love: nextTokenMass(model, tokenizer, config.prompts, loveWords, hooks),
    war: nextTokenMass(model, tokenizer, config.prompts, warWords, hooks),
  });
  const base = mass([]);

  const directions: Record<number, Direction> = {};
  const sweep = Array.from({ length: model.config.nLayer }, (_, l) => l).map((l) => {
    ctx.log(`layer ${l}…`);
    const site = `blocks.${l}.hook_resid_post`;
    const dir = meanDifferenceDirection(model, tokenizer, site, config.love, config.war, {
      label: `love − war after block ${l}`,
    });
    directions[l] = dir;
    const control = randomDirection(dir, `random-${l}`);
    return {
      layer: l,
      site,
      norm: dir.norm,
      activationNorm: dir.activationNorm,
      rows: config.scales.map((scale) => {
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

  // Generation at the layer with the largest love-minus-war shift (scale index 4).
  const shift = (row: { love: number; war: number }) => row.love - row.war - (base.love - base.war);
  const best = [...sweep].sort(
    (a, b) =>
      shift((b.rows[4] as (typeof b.rows)[number]).steered) -
      shift((a.rows[4] as (typeof a.rows)[number]).steered),
  )[0] as (typeof sweep)[number];
  ctx.log(`generation at layer ${best.layer}…`);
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
  const results = {
    seconds: Number(((performance.now() - t0) / 1000).toFixed(1)),
    baseLoss,
    baseMass: base,
    sweep,
    generationLayer: best.layer,
    generation,
  };
  const dirFiles = encodeDirection(dir);

  const report = (manifest: {
    runId: string;
    command: string;
    checkpoint?: { path: string };
  }) => `# Activation steering: love − war (issue 803)

Checkpoint \`${manifest.checkpoint?.path}\`, record \`${manifest.runId}\`. Generated by \`${manifest.command}\` (${results.seconds} s).

**Method.**
- **Direction:** the mean residual stream after a block on ${config.love.length} love lines minus that on ${config.war.length} war lines, written for this experiment and averaged over positions.
- **Steering:** adds *scale* × direction at every position. "Push" is the added vector's norm relative to the typical residual-stream norm there.
- **Control:** every row also shows a **random direction with the same norm**.
- **Next-token mass:** the probability that the next token is one of the love words (${loveWords.map((w) => `"${w.trim()}"`).join(', ')}) or the war words (${warWords.map((w) => `"${w.trim()}"`).join(', ')}), averaged over ${config.prompts.length} neutral prompts.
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

(To be written after reading the tables.)
`;
  return {
    results,
    report,
    files: {
      'direction.json': dirFiles['direction.json'],
      'direction.safetensors': dirFiles['direction.safetensors'],
    },
  };
}

export const steering: Runner<Config> = {
  name: 'steering',
  description:
    'Steer generation with a love − war direction, beside a same-norm random direction (spec §9.6)',
  needs: { checkpoint: true, dataset: 'prepared' },
  defaultCheckpoint: 'checkpoints/shakespeare-baseline/step-002250',
  defaults,
  volatile: ['seconds'],
  compareFiles: ['direction.safetensors'],
  run,
  fromLegacy: (legacy) => {
    const c = legacy.config as Record<string, unknown>;
    return {
      config: {
        love: c.love as string[],
        war: c.war as string[],
        loveWords: c.loveWords as string[],
        warWords: c.warWords as string[],
        prompts: c.prompts as string[],
        scales: c.scales as number[],
        generation: c.generation as Config['generation'],
      },
      checkpoint: legacy.checkpoint as string,
    };
  },
};
