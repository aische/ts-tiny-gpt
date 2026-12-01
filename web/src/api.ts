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
  config: { split: 'val' | 'train' } & Record<string, unknown>;
}

/** A neuron sweep (705) with the token stream and tokenizer needed to show its contexts. */
export interface LoadedSweep {
  id: string;
  manifest: SweepManifest;
  sweep: SavedSweep;
  tokens: Uint16Array;
  tokenizer: Tokenizer;
  /** False if the dataset on disk is not the one swept (contexts would be wrong). */
  dataMatches: boolean;
}

async function loadSweep(runId: string): Promise<LoadedSweep> {
  const base = `/api/experiments/neuron-sweep/${runId}`;
  const [manifest, meta, store] = await Promise.all([
    getJson<SweepManifest>(`${base}/manifest.json`),
    fetch(`${base}/neurons.json`).then((r) => r.text()),
    getBytes(`${base}/neurons.safetensors`),
  ]);
  const dataset = manifest.dataset.dir.split('/').pop() as string;
  const [tokenBytes, tokenizerJson, dataManifest] = await Promise.all([
    getBytes(`/api/data/${dataset}/${manifest.config.split}.bin`),
    getJson<unknown>(`/api/data/${dataset}/tokenizer.json`),
    fetch(`/api/data/${dataset}/manifest.json`).then((r) => r.text()),
  ]);
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(dataManifest));
  const hash = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
  return {
    id: runId,
    manifest,
    sweep: decodeSweep({ 'neurons.safetensors': store, 'neurons.json': meta }),
    tokens: new Uint16Array(tokenBytes),
    tokenizer: fromJSON(parseTokenizerJSON(tokenizerJson)),
    dataMatches: hash === manifest.dataset.manifestHash,
  };
}

export const api = {
  checkpoints: () => getJson<RunCheckpoints[]>('/api/checkpoints'),
  experiments: () => getJson<ExperimentRecord[]>('/api/experiments'),
  /** Neuron sweeps whose numeric store is present (it is not committed; see 705). */
  sweeps: async () =>
    (await api.experiments()).filter(
      (e) => e.experiment === 'neuron-sweep' && e.files.includes('neurons.safetensors'),
    ),
  loadSweep,
};
