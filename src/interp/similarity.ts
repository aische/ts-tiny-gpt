/**
 * Semantic similarity (spec §9.4, issue 801): do related words get similar
 * representations, and how does that change through the layers?
 *
 * Representations of a word:
 *   - static: its row of the token embedding `wte`
 *   - contextual: the residual stream at a hook site, at the word's position in a sentence
 *   - sentence: the residual stream averaged over all positions of a sentence
 * A word the tokenizer splits into several tokens is represented by the mean
 * over its tokens, and flagged (`multiToken`), since that mean is a crude stand-in.
 *
 * Raw cosines mislead in small models: representations share a common
 * direction (anisotropy), so even unrelated words can score 0.5. `layerSweep`
 * therefore reports every pair against a baseline of random word pairs at the
 * same layer (z-score and percentile), and also after mean-centring.
 */
import type { GPT } from '../model/gpt';
import type { Tokenizer } from '../tokenizer/tokenizer';
import { Rng } from '../util/rng';
import { allSites, record } from './recorder';

/** Cosine of the angle between two vectors: 1 same direction, 0 orthogonal, −1 opposite; NaN if either is zero. */
export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length)
    throw new RangeError(`cosine: lengths ${a.length} and ${b.length} differ`);
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i] as number;
    const y = b[i] as number;
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  if (na === 0 || nb === 0) return Number.NaN;
  return Math.max(-1, Math.min(1, dot / Math.sqrt(na * nb)));
}

/** Subtract the mean vector from every vector (removes the shared direction). */
export function meanCenter(vectors: Float64Array[]): Float64Array[] {
  const d = vectors[0]?.length ?? 0;
  const mean = new Float64Array(d);
  for (const v of vectors)
    for (let i = 0; i < d; i++) mean[i] = (mean[i] as number) + (v[i] as number) / vectors.length;
  return vectors.map((v) => v.map((x, i) => x - (mean[i] as number)));
}

export interface WordTokens {
  word: string;
  /** The text actually encoded (by default with a leading space, as words appear mid-sentence). */
  form: string;
  ids: number[];
  strings: string[];
  multiToken: boolean;
}

/** How a word is tokenized mid-sentence (with a leading space) or on its own. */
export function wordTokens(tokenizer: Tokenizer, word: string, leadingSpace = true): WordTokens {
  const form = leadingSpace ? ` ${word}` : word;
  const ids = tokenizer.encode(form, { allowSpecial: false });
  if (ids.length === 0) throw new RangeError('wordTokens: empty word');
  return {
    word,
    form,
    ids,
    strings: ids.map((id) => tokenizer.decode([id])),
    multiToken: ids.length > 1,
  };
}

/** The word's static embedding: its `wte` row (mean of rows for several tokens). */
export function tokenEmbedding(model: GPT, tokens: WordTokens): Float64Array {
  const d = model.config.dModel;
  const v = new Float64Array(d);
  for (const id of tokens.ids)
    for (let i = 0; i < d; i++)
      v[i] = (v[i] as number) + (model.wte.data[id * d + i] as number) / tokens.ids.length;
  return v;
}

/** Positions of the first occurrence of `ids` inside `sequence`, or null. */
function findSpan(sequence: number[], ids: number[]): number | null {
  outer: for (let s = 0; s + ids.length <= sequence.length; s++) {
    for (let j = 0; j < ids.length; j++) if (sequence[s + j] !== ids[j]) continue outer;
    return s;
  }
  return null;
}

/**
 * The residual stream (or any [position, d_model] site) at a word in a
 * sentence, averaged over the word's tokens. The word must be tokenized the
 * same way inside the sentence as on its own (`wordTokens`).
 */
export function contextualRepresentation(
  model: GPT,
  tokenizer: Tokenizer,
  sentence: string,
  tokens: WordTokens,
  site: string,
): Float64Array {
  return contextualRepresentations(model, tokenizer, sentence, tokens, [site])[0] as Float64Array;
}

/** Like `contextualRepresentation`, for several sites from one forward pass. */
export function contextualRepresentations(
  model: GPT,
  tokenizer: Tokenizer,
  sentence: string,
  tokens: WordTokens,
  sites: string[],
): Float64Array[] {
  const ids = tokenizer.encode(sentence, { allowSpecial: false });
  const start = findSpan(ids, tokens.ids);
  if (start === null) {
    throw new RangeError(
      `"${tokens.form}" is not tokenized as [${tokens.ids}] inside "${sentence}"`,
    );
  }
  const store = record(model, tokenizer, [sentence], {
    sites,
    positions: tokens.ids.map((_, j) => start + j),
  });
  return sites.map((site) =>
    meanRows(store.get(site, 0).data, tokens.ids.length, model.config.dModel),
  );
}

/** The mean over all positions of a sentence at each site (a crude sentence vector). */
export function sentenceRepresentations(
  model: GPT,
  tokenizer: Tokenizer,
  sentence: string,
  sites: string[],
): Float64Array[] {
  const store = record(model, tokenizer, [sentence], { sites });
  const T = store.inputs[0]?.tokenIds.length as number;
  return sites.map((site) => meanRows(store.get(site, 0).data, T, model.config.dModel));
}

function meanRows(data: ArrayLike<number>, rows: number, d: number): Float64Array {
  const v = new Float64Array(d);
  for (let r = 0; r < rows; r++)
    for (let i = 0; i < d; i++) v[i] = (v[i] as number) + (data[r * d + i] as number) / rows;
  return v;
}

/** The k vocabulary tokens whose embeddings are closest (by cosine) to token `id`. */
export function nearestNeighbours(
  model: GPT,
  id: number,
  k = 10,
): { id: number; cosine: number }[] {
  const [V, d] = model.wte.shape as [number, number];
  const row = (t: number) => model.wte.data.subarray(t * d, (t + 1) * d);
  const target = row(id);
  const scored: { id: number; cosine: number }[] = [];
  for (let t = 0; t < V; t++) if (t !== id) scored.push({ id: t, cosine: cosine(target, row(t)) });
  scored.sort((a, b) => b.cosine - a.cosine || a.id - b.id);
  return scored.slice(0, k);
}

/** The sites compared by `layerSweep`: the token embedding, then the residual stream after each block. */
export function sweepSites(model: GPT): string[] {
  const all = allSites(model.config);
  return ['hook_embed', ...all.filter((s) => s.endsWith('hook_resid_post'))];
}

export interface PairResult {
  a: string;
  b: string;
  kind: 'related' | 'control';
  /** One value per site in `sites`. */
  raw: number[];
  centered: number[];
  /** (raw − baseline mean) / baseline sd, per site. */
  z: number[];
  /** Share of random pairs with a lower raw cosine, per site. */
  percentile: number[];
}

export interface LayerSweep {
  sites: string[];
  contexts: string[];
  words: Record<string, WordTokens>;
  pairs: PairResult[];
  /** Per site: the random-pair raw cosine distribution. */
  baseline: { mean: number; sd: number; p05: number; p50: number; p95: number; n: number }[];
  /** Per site: the same after mean-centring. */
  centeredBaseline: { mean: number; sd: number }[];
}

/**
 * Compare word pairs at every layer. Each word's representation at a site is
 * its contextual representation averaged over the context sentences
 * (`{w}` is replaced by the word). Baseline: `randomPairs` pairs drawn from
 * `baselineWords`. Mean-centring subtracts the mean over all words used.
 */
export function layerSweep(
  model: GPT,
  tokenizer: Tokenizer,
  options: {
    related: [string, string][];
    controls: [string, string][];
    baselineWords: string[];
    contexts: string[];
    randomPairs?: number;
    seed?: string;
  },
): LayerSweep {
  const {
    related,
    controls,
    baselineWords,
    contexts,
    randomPairs = 300,
    seed = 'similarity',
  } = options;
  const sites = sweepSites(model);
  const pairWords = [...new Set([...related, ...controls].flat())];
  const allWords = [...new Set([...pairWords, ...baselineWords])];
  const words: Record<string, WordTokens> = Object.fromEntries(
    allWords.map((w) => [w, wordTokens(tokenizer, w)]),
  );

  // Representation of every word at every site, averaged over the contexts.
  const reps = new Map<string, Float64Array[]>();
  for (const w of allWords) {
    const perSite = sites.map(() => new Float64Array(model.config.dModel));
    for (const template of contexts) {
      const vectors = contextualRepresentations(
        model,
        tokenizer,
        template.replace('{w}', w),
        words[w] as WordTokens,
        sites,
      );
      vectors.forEach((v, s) => {
        for (let i = 0; i < v.length; i++)
          (perSite[s] as Float64Array)[i] =
            ((perSite[s] as Float64Array)[i] as number) + (v[i] as number) / contexts.length;
      });
    }
    reps.set(w, perSite);
  }
  const centered = new Map<string, Float64Array[]>();
  sites.forEach((_, s) => {
    const c = meanCenter(allWords.map((w) => (reps.get(w) as Float64Array[])[s] as Float64Array));
    allWords.forEach((w, i) => {
      if (!centered.has(w)) centered.set(w, []);
      (centered.get(w) as Float64Array[])[s] = c[i] as Float64Array;
    });
  });
  const cos = (m: Map<string, Float64Array[]>, a: string, b: string, s: number) =>
    cosine(
      (m.get(a) as Float64Array[])[s] as Float64Array,
      (m.get(b) as Float64Array[])[s] as Float64Array,
    );

  // Random pairs of distinct baseline words.
  const rng = new Rng(seed);
  const randoms: [string, string][] = [];
  while (randoms.length < randomPairs) {
    const a = baselineWords[rng.int(baselineWords.length)] as string;
    const b = baselineWords[rng.int(baselineWords.length)] as string;
    if (a !== b) randoms.push([a, b]);
  }
  const stats = (xs: number[]) => {
    const sorted = [...xs].sort((x, y) => x - y);
    const mean = xs.reduce((p, x) => p + x, 0) / xs.length;
    const sd = Math.sqrt(xs.reduce((p, x) => p + (x - mean) ** 2, 0) / (xs.length - 1));
    const q = (f: number) =>
      sorted[Math.min(sorted.length - 1, Math.floor(f * sorted.length))] as number;
    return { mean, sd, p05: q(0.05), p50: q(0.5), p95: q(0.95), n: xs.length, sorted };
  };
  const rawBase = sites.map((_, s) => stats(randoms.map(([a, b]) => cos(reps, a, b, s))));
  const centeredBase = sites.map((_, s) => stats(randoms.map(([a, b]) => cos(centered, a, b, s))));

  const pairs: PairResult[] = [
    ...related.map(([a, b]) => ({ a, b, kind: 'related' as const })),
    ...controls.map(([a, b]) => ({ a, b, kind: 'control' as const })),
  ].map(({ a, b, kind }) => {
    const raw = sites.map((_, s) => cos(reps, a, b, s));
    return {
      a,
      b,
      kind,
      raw,
      centered: sites.map((_, s) => cos(centered, a, b, s)),
      z: raw.map((r, s) => (r - (rawBase[s]?.mean as number)) / (rawBase[s]?.sd as number)),
      percentile: raw.map(
        (r, s) => (rawBase[s]?.sorted.filter((x) => x < r).length as number) / randomPairs,
      ),
    };
  });
  return {
    sites,
    contexts,
    words,
    pairs,
    baseline: rawBase.map(({ sorted: _sorted, ...rest }) => rest),
    centeredBaseline: centeredBase.map(({ mean, sd }) => ({ mean, sd })),
  };
}

/**
 * The `count` most frequent single-token lower-case words (" word", 3+ letters)
 * in a token stream, without the leading space and excluding `exclude`: a
 * baseline vocabulary for random word pairs. Ties keep first-occurrence order.
 */
export function frequentWords(
  tokens: ArrayLike<number>,
  tokenizer: Tokenizer,
  count: number,
  exclude: Set<string> = new Set(),
): string[] {
  const counts = new Map<number, number>();
  for (let i = 0; i < tokens.length; i++)
    counts.set(tokens[i] as number, (counts.get(tokens[i] as number) ?? 0) + 1);
  return [...counts.entries()]
    .map(([id, n]) => ({ text: tokenizer.decode([id]), n }))
    .filter(({ text }) => /^ [a-z]{3,}$/.test(text) && !exclude.has(text.slice(1)))
    .sort((a, b) => b.n - a.n)
    .slice(0, count)
    .map(({ text }) => text.slice(1));
}
