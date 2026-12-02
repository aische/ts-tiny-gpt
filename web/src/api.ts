/** Client for the lab server's read-only API (web/lab-server.ts). */
import { decodeSweep, type SavedSweep } from '../../src/interp/neuron-store';
import { fromJSON, parseTokenizerJSON } from '../../src/tokenizer/serialize';
import type { Tokenizer } from '../../src/tokenizer/tokenizer';

export interface CheckpointSummary {
  name: string;
  /** "<run>/<checkpoint>", the id used to load it. */
  path: string;
  step: number | null;
  valLoss: number | null;
  valStep: number | null;
  params: number | null;
  /** Size of model.safetensors. */
  bytes: number | null;
  createdAt: string | null;
}

export interface RunCheckpoints {
  run: string;
  latest: string | null;
  checkpoints: CheckpointSummary[];
}

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return (await response.json()) as T;
}

async function getBytes(url: string): Promise<ArrayBuffer> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response.arrayBuffer();
}

export interface ExperimentRecord {
  experiment: string;
  runId: string;
  files: string[];
}

/** The parts of a neuron-sweep record's manifest (src/interp/experiment.ts) the explorer uses. */
export interface SweepManifest {
  runId: string;
  createdAt: string;
  checkpoint: { path: string; step: number | null; modelSha256: string };
  dataset: { dir: string; manifestHash: string };
  /** The split swept (SAE feature sweeps, 901, always sweep 'val'). */
  config: { split?: 'val' | 'train' } & Record<string, unknown>;
}

/** A neuron sweep (705) with the token stream and tokenizer needed to show its contexts. */
export interface LoadedSweep {
  /** "<experiment>/<run-id>". */
  id: string;
  /** MLP neurons (neuron-sweep, 705) or a sparse autoencoder's features (sae, 901). */
  kind: 'neurons' | 'features';
  split: 'val' | 'train';
  manifest: SweepManifest;
  sweep: SavedSweep;
  tokens: Uint16Array;
  tokenizer: Tokenizer;
  /** False if the dataset on disk is not the one swept (contexts would be wrong). */
  dataMatches: boolean;
}

/** Records the Neuron Explorer can show: neuron sweeps and SAE feature sweeps with their stores. */
const SWEEP_FILES: Record<string, { kind: LoadedSweep['kind']; prefix: string }> = {
  'neuron-sweep': { kind: 'neurons', prefix: 'neurons' },
  sae: { kind: 'features', prefix: 'features' },
};

async function loadSweep(id: string): Promise<LoadedSweep> {
  const [experiment = '', runId = ''] = id.split('/');
  const files = SWEEP_FILES[experiment];
  if (!files) throw new Error(`${id} is not a sweep`);
  const base = `/api/experiments/${experiment}/${runId}`;
  const [manifest, meta, store] = await Promise.all([
    getJson<SweepManifest>(`${base}/manifest.json`),
    fetch(`${base}/${files.prefix}.json`).then((r) => r.text()),
    getBytes(`${base}/${files.prefix}.safetensors`),
  ]);
  const split = manifest.config.split ?? 'val';
  const dataset = manifest.dataset.dir.split('/').pop() as string;
  const [tokenBytes, tokenizerJson, dataManifest] = await Promise.all([
    getBytes(`/api/data/${dataset}/${split}.bin`),
    getJson<unknown>(`/api/data/${dataset}/tokenizer.json`),
    fetch(`/api/data/${dataset}/manifest.json`).then((r) => r.text()),
  ]);
  const hash = await sha256Hex(dataManifest);
  return {
    id,
    kind: files.kind,
    split,
    manifest,
    sweep: decodeSweep({ 'neurons.safetensors': store, 'neurons.json': meta }),
    tokens: new Uint16Array(tokenBytes),
    tokenizer: fromJSON(parseTokenizerJSON(tokenizerJson)),
    dataMatches: hash === manifest.dataset.manifestHash,
  };
}

async function sha256Hex(text: string): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

/** A prepared dataset's validation split, its tokenizer and manifest (for bits per byte, 904). */
export interface ValidationSplit {
  /** data/prepared/<name> */
  dir: string;
  manifest: {
    source: { sha256: string };
    cleaning: Record<string, unknown>;
    split: Record<string, unknown>;
  };
  /** SHA-256 of manifest.json, as runs record it (config.json → data.manifestHash). */
  manifestHash: string;
  val: Uint16Array;
  tokenizer: Tokenizer;
}

async function validationSplit(dir: string): Promise<ValidationSplit> {
  const name = dir.split('/').pop() as string;
  const [manifestText, tokenizerJson, val] = await Promise.all([
    fetch(`/api/data/${name}/manifest.json`).then((r) => {
      if (!r.ok) throw new Error(`${dir} not found`);
      return r.text();
    }),
    getJson<unknown>(`/api/data/${name}/tokenizer.json`),
    getBytes(`/api/data/${name}/val.bin`),
  ]);
  return {
    dir,
    manifest: JSON.parse(manifestText),
    manifestHash: await sha256Hex(manifestText),
    val: new Uint16Array(val),
    tokenizer: fromJSON(parseTokenizerJSON(tokenizerJson)),
  };
}

export const api = {
  checkpoints: () => getJson<RunCheckpoints[]>('/api/checkpoints'),
  experiments: () => getJson<ExperimentRecord[]>('/api/experiments'),
  /** Neuron and SAE feature sweeps whose numeric store is present (it is not committed; see 705, 901). */
  sweeps: async () =>
    (await api.experiments()).filter((e) => {
      const files = SWEEP_FILES[e.experiment];
      return files !== undefined && e.files.includes(`${files.prefix}.safetensors`);
    }),
  loadSweep,
  validationSplit,
};
