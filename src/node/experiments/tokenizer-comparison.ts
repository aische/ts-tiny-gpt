/**
 * How does vocabulary size change tokenization of Tiny Shakespeare? (issue 105)
 *
 * Trains BPE tokenizers of several sizes on the training split and measures
 * them on the training and the held-out validation split.
 */
import { trainBpe } from '../../tokenizer/bpe-train';
import { GPT2_PATTERN } from '../../tokenizer/pretokenize';
import { END_OF_TEXT, Tokenizer } from '../../tokenizer/tokenizer';
import { splitTrainVal } from '../../training/dataset';
import type { ExperimentContext, Runner } from './framework';

const defaults = {
  vocabSizes: [2000, 4000, 8000],
  valFraction: 0.1,
  specialTokens: [END_OF_TEXT],
  minFrequency: 2,
  rareThreshold: 5,
  /** Spec §3.1 model, for parameter and compute estimates. */
  model: { dModel: 128, nLayer: 4, dFF: 512, nCtx: 128 },
  /** Batch shape for "steps per epoch" (D-11). */
  batch: { batchSize: 16, seqLen: 128 },
  /** Probe texts, with the leading space words have mid-sentence (see pretokenize.ts). */
  probes: [
    ' kingdom',
    ' understanding',
    ' Romeo',
    ' thou art',
    ' wherefore',
    ' Northumberland',
    ' unfathomable',
    ' smartphone',
    'ROMEO:\nWherefore art thou Romeo?',
  ],
};
type Config = typeof defaults;

interface Row {
  vocabSize: number;
  merges: number;
  train: { tokens: number; bytesPerToken: number; stepsPerEpoch: number };
  val: { tokens: number; bytesPerToken: number };
  learnedTokens: { unused: number; rare: number; total: number };
  valTokensRareInTrain: number;
  params: { embedding: number; total: number; embeddingShare: number };
  compute: { flopsPerToken: number; gflopPerEpoch: number };
  probes: Record<string, string[]>;
}

const visible = (s: string) => s.replace(/ /g, '␣').replace(/\n/g, '↵');
const fmt = (n: number) => n.toLocaleString('en');
const pct = (x: number) => `${(100 * x).toFixed(1)}%`;

async function run(ctx: ExperimentContext, config: Config) {
  const raw = ctx.raw as NonNullable<ExperimentContext['raw']>;
  const text = new TextDecoder().decode(raw.bytes);
  const { train, val, splitIndex } = splitTrainVal(text, config.valFraction);
  const utf8Length = (s: string) => new TextEncoder().encode(s).length;
  const trainBytes = utf8Length(train);
  const valBytes = utf8Length(val);

  /** Parameter count of the spec model with vocabulary V (D-10 breakdown). */
  const paramCount = (V: number) => {
    const { dModel: d, nLayer: L, dFF: ff, nCtx } = config.model;
    const perBlock = 4 * d + (3 * d * d + 3 * d) + (d * d + d) + (d * ff + ff) + (ff * d + d);
    const embedding = V * d;
    return { embedding, total: embedding + nCtx * d + L * perBlock + 2 * d };
  };
  /** Training FLOPs per token, forward + backward ≈ 3× forward (D-11 estimate). */
  const flopsPerToken = (V: number) => {
    const { dModel: d, nLayer: L, dFF: ff } = config.model;
    const T = config.batch.seqLen;
    return 3 * (2 * L * (4 * d * d + 2 * d * ff) + 2 * d * V + 4 * L * T * d);
  };

  // Train once at the largest size. Smaller vocabularies are prefixes of the merge list (issue 102).
  const largest = Math.max(...config.vocabSizes);
  ctx.log(`training BPE to ${largest} tokens…`);
  const t0 = performance.now();
  const full = trainBpe(train, {
    vocabSize: largest,
    specialTokens: config.specialTokens,
    minFrequency: config.minFrequency,
  });
  const trainSeconds = (performance.now() - t0) / 1000;
  if (full.vocabSize !== largest)
    throw new Error(
      `Training stopped early at ${full.vocabSize} tokens; lower the largest vocab size`,
    );
  const tokenizerFor = (V: number) => {
    const merges = full.merges.slice(0, V - 256 - config.specialTokens.length);
    const specialTokens = Object.fromEntries(
      config.specialTokens.map((s, i) => [s, 256 + merges.length + i]),
    );
    return new Tokenizer({ merges, specialTokens, pattern: full.pattern });
  };
  // Sanity check of the prefix shortcut against training the smallest size directly.
  const smallest = Math.min(...config.vocabSizes);
  const direct = trainBpe(train, { vocabSize: smallest, specialTokens: config.specialTokens });
  if (JSON.stringify(direct.merges) !== JSON.stringify(tokenizerFor(smallest).merges)) {
    throw new Error('Prefix shortcut does not match direct training');
  }

  const tokensPerStep = config.batch.batchSize * config.batch.seqLen;
  const rows = config.vocabSizes.map((V): Row => {
    const tok = tokenizerFor(V);
    const trainIds = tok.encode(train);
    const valIds = tok.encode(val);
    const trainCounts = new Map<number, number>();
    for (const id of trainIds) trainCounts.set(id, (trainCounts.get(id) ?? 0) + 1);
    const learnedIds = tok.merges.map((_, i) => 256 + i);
    const countOf = (id: number) => trainCounts.get(id) ?? 0;
    const unused = learnedIds.filter((id) => countOf(id) === 0).length;
    const rare = learnedIds.filter(
      (id) => countOf(id) > 0 && countOf(id) < config.rareThreshold,
    ).length;
    const valRareInTrain = valIds.filter((id) => countOf(id) < config.rareThreshold).length;
    const params = paramCount(V);
    return {
      vocabSize: V,
      merges: tok.merges.length,
      train: {
        tokens: trainIds.length,
        bytesPerToken: trainBytes / trainIds.length,
        stepsPerEpoch: trainIds.length / tokensPerStep,
      },
      val: { tokens: valIds.length, bytesPerToken: valBytes / valIds.length },
      learnedTokens: { unused, rare, total: learnedIds.length },
      valTokensRareInTrain: valRareInTrain / valIds.length,
      params: { ...params, embeddingShare: params.embedding / params.total },
      compute: {
        flopsPerToken: flopsPerToken(V),
        gflopPerEpoch: (trainIds.length * flopsPerToken(V)) / 1e9,
      },
      probes: Object.fromEntries(
        config.probes.map((p) => [p, tok.encode(p).map((id) => tok.tokenToString(id))]),
      ),
    };
  });
  const results = { trainSeconds, rows };
  const T = config.rareThreshold;
  const head = (cols: string[]) => `| ${cols.join(' | ')} |\n|${cols.map(() => '---').join('|')}|`;
  const line = (cells: (string | number)[]) => `| ${cells.join(' | ')} |`;

  const report = (manifest: {
    runId: string;
    git: { sha: string | null; dirty: boolean };
    dataset?: { file?: string };
  }) => `# Tokenizer comparison: ${manifest.runId}

- **Data:** \`${manifest.dataset?.file}\` (${fmt(raw.bytes.length)} bytes). Train: first ${pct(1 - config.valFraction)} (${fmt(trainBytes)} bytes); validation: the rest (${fmt(valBytes)} bytes), cut at a line boundary (index ${fmt(splitIndex)}).
- **Tokenizers:** byte-level BPE, ${full.pattern === GPT2_PATTERN ? 'GPT-2' : 'custom'} pre-tokenizer, \`${END_OF_TEXT}\` special token, trained on the train split only. One training run to ${fmt(largest)} (${trainSeconds.toFixed(1)} s); smaller sizes are prefixes of its merge list.
- **Code:** \`${(manifest.git.sha ?? '').slice(0, 7)}\`${manifest.git.dirty ? ' (with uncommitted changes)' : ''}

## Compression

${head(['Vocab', 'Train tokens', 'Train bytes/token', 'Val tokens', 'Val bytes/token', 'Steps/epoch (16×128)'])}
${rows.map((r) => line([fmt(r.vocabSize), fmt(r.train.tokens), r.train.bytesPerToken.toFixed(2), fmt(r.val.tokens), r.val.bytesPerToken.toFixed(2), fmt(Math.round(r.train.stepsPerEpoch))])).join('\n')}

## Rare tokens

Learned tokens are the merges (ids ≥ 256). "Rare" means used 1–${T - 1} times when the train split is encoded.

${head(['Vocab', 'Learned tokens', 'Never used in train', 'Rare in train', 'Val tokens that are rare/unused in train'])}
${rows.map((r) => line([fmt(r.vocabSize), fmt(r.learnedTokens.total), `${fmt(r.learnedTokens.unused)} (${pct(r.learnedTokens.unused / r.learnedTokens.total)})`, `${fmt(r.learnedTokens.rare)} (${pct(r.learnedTokens.rare / r.learnedTokens.total)})`, pct(r.valTokensRareInTrain)])).join('\n')}

## Model size and compute (spec model: d=128, 4 layers, d_ff=512, ctx 128)

${head(['Vocab', 'Token embedding params', 'Total params', 'Embedding share', 'Train FLOPs/token', 'GFLOP per epoch'])}
${rows.map((r) => line([fmt(r.vocabSize), fmt(r.params.embedding), fmt(r.params.total), pct(r.params.embeddingShare), `${(r.compute.flopsPerToken / 1e6).toFixed(2)} M`, fmt(Math.round(r.compute.gflopPerEpoch))])).join('\n')}

## Probe segmentations

Tokens separated by \`·\`; \`␣\` is a space, \`↵\` a newline.

${head(['Probe', ...rows.map((r) => fmt(r.vocabSize))])}
${config.probes.map((p) => line([`\`${visible(p)}\``, ...rows.map((r) => `\`${(r.probes[p] ?? []).map(visible).join('·')}\``)])).join('\n')}
`;
  return { results, report };
}

export const tokenizerComparison: Runner<Config> = {
  name: 'tokenizer-comparison',
  description: 'Compare BPE vocabularies of several sizes on Tiny Shakespeare (issue 105)',
  needs: { checkpoint: false, dataset: 'raw' },
  defaultData: 'data/raw/tinyshakespeare.txt',
  defaults,
  volatile: ['trainSeconds'],
  run,
  fromLegacy: (legacy) => {
    const c = legacy.config as Omit<Config, 'probes'>;
    return {
      config: {
        vocabSizes: c.vocabSizes,
        valFraction: c.valFraction,
        specialTokens: c.specialTokens,
        minFrequency: c.minFrequency,
        rareThreshold: c.rareThreshold,
        model: c.model,
        batch: c.batch,
        probes: legacy.probes as string[],
      },
    };
  },
};
