/**
 * Activation recording (spec §9.1, issue 701).
 *
 * Runs the model on each input text and copies the activations at the chosen
 * hook sites (D-6), keeping only the selected token positions and heads, so
 * the memory cost is under control. Each record knows the input text, its
 * token ids and strings, the positions and heads it holds, the layer, and
 * the checkpoint the model came from.
 *
 * Recording only reads: hooks return nothing, so the model's outputs are
 * exactly the same with and without recording.
 *
 * Axes per site (the batch axis is dropped, one input is recorded at a time):
 *
 *   hook_embed, hook_pos_embed, blocks.l.hook_resid_*, attn.hook_out,
 *   mlp.hook_out, ln_f.hook_normalized       [position, d_model]
 *   attn.hook_q / _k / _v / _z              [head, position, d_head]
 *   attn.hook_pattern                       [head, position, key]   (query position × key position)
 *   mlp.hook_pre / _post                    [position, d_ff]        (the "neurons")
 *   hook_logits                             [position, vocab]
 *
 * Position selection applies to the `position` axis (for patterns: the query);
 * the key axis always keeps every earlier token.
 */
import { noGrad } from '../autograd/graph';
import { decodeSafetensors, encodeSafetensors } from '../io/safetensors';
import type { ModelConfig } from '../model/config';
import type { GPT } from '../model/gpt';
import type { SiteMatcher } from '../nn/hooks';
import { Tensor } from '../tensor/tensor';
import type { Tokenizer } from '../tokenizer/tokenizer';

export type Axis = 'position' | 'head' | 'key' | 'd_model' | 'd_head' | 'd_ff' | 'vocab';

/** The axes of a site's activation (without the batch axis), or null for an unknown site. */
export function siteAxes(site: string): Axis[] | null {
  const suffix = site.replace(/^blocks\.\d+\./, '');
  if (/^attn\.hook_(q|k|v|z)$/.test(suffix)) return ['head', 'position', 'd_head'];
  if (suffix === 'attn.hook_pattern') return ['head', 'position', 'key'];
  if (/^mlp\.hook_(pre|post)$/.test(suffix)) return ['position', 'd_ff'];
  if (suffix === 'hook_logits') return ['position', 'vocab'];
  if (
    /^(hook_embed|hook_pos_embed|hook_resid_(pre|mid|post)|attn\.hook_out|mlp\.hook_out|ln_f\.hook_normalized)$/.test(
      suffix,
    )
  ) {
    return ['position', 'd_model'];
  }
  return null;
}

/** Every hook site of a model with this config, in forward order. */
export function allSites(config: Pick<ModelConfig, 'nLayer'>): string[] {
  const block = (l: number) => [
    `blocks.${l}.hook_resid_pre`,
    ...['q', 'k', 'v', 'pattern', 'z', 'out'].map((s) => `blocks.${l}.attn.hook_${s}`),
    `blocks.${l}.hook_resid_mid`,
    ...['pre', 'post', 'out'].map((s) => `blocks.${l}.mlp.hook_${s}`),
    `blocks.${l}.hook_resid_post`,
  ];
  return [
    'hook_embed',
    'hook_pos_embed',
    ...Array.from({ length: config.nLayer }, (_, l) => block(l)).flat(),
    'ln_f.hook_normalized',
    'hook_logits',
  ];
}

export interface RecordOptions {
  /** Which sites to record: names, regular expressions or predicates (any match counts). */
  sites: SiteMatcher | readonly SiteMatcher[];
  /** Token positions to keep: all (default), the last one, or a list (negative = from the end). */
  positions?: 'all' | 'last' | readonly number[];
  /** Heads to keep at per-head sites (default all). */
  heads?: readonly number[];
  /** Name of the checkpoint the model came from, stored with every record. */
  checkpoint?: string;
  /** Refuse to record if the estimate exceeds this many bytes (default 256 MiB). */
  maxBytes?: number;
}

export interface RecordedInput {
  index: number;
  text: string;
  tokenIds: number[];
  /** Each token as text (bytes that aren't valid UTF-8 on their own show as U+FFFD). */
  tokenStrings: string[];
}

export interface ActivationRecord {
  site: string;
  /** Transformer layer, or null for sites outside the blocks. */
  layer: number | null;
  inputIndex: number;
  axes: Axis[];
  shape: number[];
  /** Token positions held on the `position` axis, in order. */
  positions: number[];
  /** Heads held on the `head` axis, or null for sites without one. */
  heads: number[] | null;
  data: Float32Array | Float64Array;
}

export class RecordingTooLargeError extends Error {
  override name = 'RecordingTooLargeError';
}

/** Recorded activations with their context, plus lookups for analysis and the UI. */
export class ActivationStore {
  private readonly bySiteInput = new Map<string, ActivationRecord>();

  constructor(
    readonly inputs: RecordedInput[],
    readonly records: ActivationRecord[],
    readonly checkpoint: string | null,
  ) {
    for (const r of records) this.bySiteInput.set(`${r.inputIndex}\u0000${r.site}`, r);
  }

  /** Recorded sites, in forward order. */
  sites(): string[] {
    return [...new Set(this.records.map((r) => r.site))];
  }

  get(site: string, inputIndex: number): ActivationRecord {
    const r = this.bySiteInput.get(`${inputIndex}\u0000${site}`);
    if (!r) throw new RangeError(`no record of "${site}" for input ${inputIndex}`);
    return r;
  }

  /** Bytes of activation data held. */
  byteSize(): number {
    return this.records.reduce((s, r) => s + r.data.byteLength, 0);
  }

  /**
   * One MLP neuron's activation at every recorded token: which tokens make it
   * fire (spec §9.3). `site` is "mlp.hook_post" (after GELU, default) or "mlp.hook_pre".
   */
  forNeuron(
    layer: number,
    neuron: number,
    site: 'mlp.hook_post' | 'mlp.hook_pre' = 'mlp.hook_post',
  ): { inputIndex: number; position: number; tokenId: number; token: string; value: number }[] {
    const name = `blocks.${layer}.${site}`;
    return this.records
      .filter((r) => r.site === name)
      .flatMap((r) => {
        const width = r.shape[1] as number;
        if (neuron < 0 || neuron >= width)
          throw new RangeError(`neuron ${neuron} not in 0..${width - 1}`);
        const input = this.inputs[r.inputIndex] as RecordedInput;
        return r.positions.map((position, p) => ({
          inputIndex: r.inputIndex,
          position,
          tokenId: input.tokenIds[position] as number,
          token: input.tokenStrings[position] as string,
          value: r.data[p * width + neuron] as number,
        }));
      });
  }

  /** One head's attention pattern per input: rows are the recorded query positions, columns all keys. */
  forHead(
    layer: number,
    head: number,
  ): {
    inputIndex: number;
    positions: number[];
    tokens: string[];
    pattern: Float32Array | Float64Array;
  }[] {
    const name = `blocks.${layer}.attn.hook_pattern`;
    return this.records
      .filter((r) => r.site === name)
      .map((r) => {
        const h = (r.heads as number[]).indexOf(head);
        if (h < 0) throw new RangeError(`head ${head} was not recorded (recorded: ${r.heads})`);
        const [, P, T] = r.shape as [number, number, number];
        return {
          inputIndex: r.inputIndex,
          positions: r.positions,
          tokens: (this.inputs[r.inputIndex] as RecordedInput).tokenStrings,
          pattern: r.data.slice(h * P * T, (h + 1) * P * T),
        };
      });
  }
}

function matcherList(sites: RecordOptions['sites']): ((name: string) => boolean)[] {
  const list = Array.isArray(sites) ? sites : [sites as SiteMatcher];
  return list.map((m: SiteMatcher) =>
    typeof m === 'string'
      ? (n: string) => n === m
      : m instanceof RegExp
        ? (n: string) => m.test(n)
        : m,
  );
}

function selectPositions(selector: RecordOptions['positions'], T: number): number[] {
  if (selector === undefined || selector === 'all') return Array.from({ length: T }, (_, i) => i);
  if (selector === 'last') return [T - 1];
  return selector.map((p) => {
    const q = p < 0 ? T + p : p;
    if (!Number.isInteger(q) || q < 0 || q >= T) {
      throw new RangeError(`position ${p} is outside an input of ${T} tokens`);
    }
    return q;
  });
}

/** Size of an axis for an input of T tokens, after selection. */
function axisSize(
  axis: Axis,
  config: ModelConfig,
  T: number,
  positions: number,
  heads: number,
): number {
  switch (axis) {
    case 'position':
      return positions;
    case 'head':
      return heads;
    case 'key':
      return T;
    case 'd_model':
      return config.dModel;
    case 'd_head':
      return config.dModel / config.nHead;
    case 'd_ff':
      return config.dFF;
    case 'vocab':
      return config.vocabSize;
  }
}

/**
 * Bytes a recording will take, computed from the model config and the input
 * lengths alone (no forward pass), so it can be checked before running.
 */
export function estimateRecordingBytes(
  config: ModelConfig,
  tokenCounts: readonly number[],
  options: RecordOptions,
  bytesPerValue = 4,
): number {
  const sites = allSites(config).filter((s) => matcherList(options.sites).some((m) => m(s)));
  let values = 0;
  for (const T of tokenCounts) {
    const P = selectPositions(options.positions, T).length;
    const H = options.heads?.length ?? config.nHead;
    for (const site of sites) {
      values += (siteAxes(site) as Axis[]).reduce((n, a) => n * axisSize(a, config, T, P, H), 1);
    }
  }
  return values * bytesPerValue;
}

/** Run the model on each text and record the selected activations. */
export function record(
  model: GPT,
  tokenizer: Tokenizer,
  texts: readonly string[],
  options: RecordOptions,
): ActivationStore {
  const { config } = model;
  const heads = options.heads
    ? [...options.heads]
    : Array.from({ length: config.nHead }, (_, h) => h);
  for (const h of heads) {
    if (!Number.isInteger(h) || h < 0 || h >= config.nHead) {
      throw new RangeError(`head ${h} is not in 0..${config.nHead - 1}`);
    }
  }
  const matchers = matcherList(options.sites);
  const sites = allSites(config).filter((s) => matchers.some((m) => m(s)));
  if (sites.length === 0) throw new RangeError('record: no hook site matches options.sites');

  const inputs: RecordedInput[] = texts.map((text, index) => {
    const tokenIds = tokenizer.encode(text);
    if (tokenIds.length === 0) throw new RangeError(`record: input ${index} is empty`);
    if (tokenIds.length > config.nCtx) {
      throw new RangeError(
        `record: input ${index} has ${tokenIds.length} tokens, more than the context of ${config.nCtx}`,
      );
    }
    return { index, text, tokenIds, tokenStrings: tokenIds.map((id) => tokenizer.decode([id])) };
  });
  const bytesPerValue = model.wte.dtype === 'f64' ? 8 : 4;
  const estimate = estimateRecordingBytes(
    config,
    inputs.map((i) => i.tokenIds.length),
    options,
    bytesPerValue,
  );
  const maxBytes = options.maxBytes ?? 256 * 2 ** 20;
  if (estimate > maxBytes) {
    throw new RecordingTooLargeError(
      `record: would take ${(estimate / 2 ** 20).toFixed(1)} MiB, more than maxBytes ${(maxBytes / 2 ** 20).toFixed(1)} MiB; ` +
        'record fewer sites, positions or heads, or raise maxBytes',
    );
  }

  const records: ActivationRecord[] = [];
  for (const input of inputs) {
    const T = input.tokenIds.length;
    const positions = selectPositions(options.positions, T);
    const capture = (
      act: { data: Float32Array | Float64Array; shape: readonly number[] },
      site: string,
      layer?: number,
    ) => {
      const axes = siteAxes(site) as Axis[];
      const full = act.shape.slice(1); // drop the batch axis (B = 1)
      const shape = axes.map((a, i) =>
        a === 'position' ? positions.length : a === 'head' ? heads.length : (full[i] as number),
      );
      const data = new (act.data.constructor as typeof Float32Array)(
        shape.reduce((n, s) => n * s, 1),
      );
      const keptHeads = axes[0] === 'head' ? heads : [0];
      const posAxis = axes.indexOf('position');
      const inner = full.slice(posAxis + 1).reduce((n, s) => n * (s as number), 1); // values per position
      const perHead = (full[posAxis] as number) * inner;
      let o = 0;
      for (const h of keptHeads) {
        for (const p of positions) {
          const start = h * perHead + p * inner;
          data.set(act.data.subarray(start, start + inner), o);
          o += inner;
        }
      }
      records.push({
        site,
        layer: layer ?? null,
        inputIndex: input.index,
        axes,
        shape,
        positions,
        heads: axes[0] === 'head' ? heads : null,
        data,
      });
    };
    noGrad(() =>
      model.hooks.scoped(
        [
          [
            (name: string) => sites.includes(name),
            (act, ctx) => {
              capture(act, ctx.name, ctx.layer);
              return undefined;
            },
          ],
        ],
        () => model.forward(input.tokenIds, { B: 1, T }),
      ),
    );
  }
  return new ActivationStore(inputs, records, options.checkpoint ?? null);
}

// --- Saving stores (for offline analysis and the UI) ---

export const ACTIVATION_STORE_VERSION = 1;

/** The two files of a saved store: the activation data, and everything else as JSON. */
export interface ActivationStoreFiles {
  'activations.safetensors': Uint8Array;
  'activations.json': string;
}

/** Tensor name of a record in the safetensors file. */
const tensorName = (r: Pick<ActivationRecord, 'inputIndex' | 'site'>) =>
  `${r.inputIndex}/${r.site}`;

export function encodeActivationStore(store: ActivationStore): ActivationStoreFiles {
  const tensors: Record<string, Tensor> = {};
  for (const r of store.records) tensors[tensorName(r)] = new Tensor(r.data, r.shape);
  const meta = {
    version: ACTIVATION_STORE_VERSION,
    checkpoint: store.checkpoint,
    inputs: store.inputs,
    records: store.records.map(({ data: _data, ...rest }) => rest),
  };
  return {
    'activations.safetensors': encodeSafetensors(tensors, { format: 'tinygpt-activations' }),
    'activations.json': `${JSON.stringify(meta, null, 2)}\n`,
  };
}

export function decodeActivationStore(files: {
  'activations.safetensors': Uint8Array | ArrayBuffer;
  'activations.json': string;
}): ActivationStore {
  const meta = JSON.parse(files['activations.json']) as {
    version: number;
    checkpoint: string | null;
    inputs: RecordedInput[];
    records: Omit<ActivationRecord, 'data'>[];
  };
  if (meta.version !== ACTIVATION_STORE_VERSION) {
    throw new RangeError(`activations.json: version ${meta.version} is not supported`);
  }
  const { tensors } = decodeSafetensors(files['activations.safetensors']);
  const records = meta.records.map((r) => {
    const t = tensors[tensorName(r)];
    if (!t) throw new RangeError(`activations.safetensors has no tensor "${tensorName(r)}"`);
    return { ...r, data: t.data };
  });
  return new ActivationStore(meta.inputs, records, meta.checkpoint);
}
