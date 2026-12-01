import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { encodeCheckpoint } from '../../src/io/checkpoint';
import { TEST_TINY_CONFIG } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { saveCheckpoint } from '../../src/node/fs-checkpoint';
import { DEFAULT_TRAIN_CONFIG, Trainer } from '../../src/training/trainer';
import { handleLabRequest, type LabRoots } from '../../web/lab-server';

let root: string;
let roots: LabRoots;
const text = (body: string | Uint8Array) =>
  typeof body === 'string' ? body : new TextDecoder().decode(body);
const get = async (path: string) => {
  const r = await handleLabRequest(path, roots);
  if (!r) throw new Error(`not an API path: ${path}`);
  return r;
};

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), 'lab-'));
  roots = {
    checkpoints: join(root, 'checkpoints'),
    runs: join(root, 'runs'),
    experiments: join(root, 'experiments'),
    data: join(root, 'data'),
  };
  const model = new GPT(TEST_TINY_CONFIG);
  const trainer = new Trainer(
    model,
    {
      train: new Uint16Array(500).map((_, i) => i % 64),
      val: new Uint16Array(100).map((_, i) => i % 64),
    },
    { ...DEFAULT_TRAIN_CONFIG, steps: 3, batchSize: 2, seqLen: 8, warmupSteps: 1, evalBatches: 1 },
  );
  trainer.trainStep();
  trainer.evaluate();
  for (const step of [1, 2]) {
    await saveCheckpoint(
      join(roots.checkpoints, 'demo'),
      step,
      encodeCheckpoint(model, { trainer, run: 'demo' }),
    );
  }
  await mkdir(join(roots.checkpoints, 'empty-run'), { recursive: true });
  await mkdir(join(roots.runs, 'demo'), { recursive: true });
  await writeFile(join(roots.runs, 'demo', 'config.json'), '{"run":"demo"}');
  await writeFile(join(roots.runs, 'demo', 'metrics.jsonl'), '{"type":"train","step":1}\n');
  await mkdir(join(roots.experiments, 'exp', '2026-01-01'), { recursive: true });
  await writeFile(join(roots.experiments, 'exp', '2026-01-01', 'report.md'), '# Report');
  await mkdir(join(roots.data, 'shakes'), { recursive: true });
  await writeFile(join(roots.data, 'shakes', 'val.bin'), new Uint8Array([1, 0, 2, 0]));
  await writeFile(join(roots.data, 'shakes', 'secret.txt'), 'nope');
  // A file next to the served folders that a traversal would reach.
  await mkdir(join(root, 'outside'), { recursive: true });
  await writeFile(join(root, 'outside', 'report.md'), 'SECRET');
  await writeFile(join(root, 'outside', 'meta.json'), '"SECRET"');
});
afterAll(async () => {
  await rm(root, { recursive: true, force: true });
});

describe('lab server', () => {
  it('lists runs with their complete checkpoints and latest pointer', async () => {
    const r = await get('/api/checkpoints');
    expect(r.status).toBe(200);
    const runs = JSON.parse(text(r.body));
    expect(runs).toHaveLength(1); // runs without checkpoints are left out
    expect(runs[0]).toMatchObject({ run: 'demo', latest: 'step-000002' });
    expect(runs[0].checkpoints.map((c: { path: string }) => c.path)).toEqual([
      'demo/step-000001',
      'demo/step-000002',
    ]);
    expect(runs[0].checkpoints[0].bytes).toBeGreaterThan(1000);
    expect(runs[0].checkpoints[0]).toMatchObject({
      step: 1,
      params: new GPT(TEST_TINY_CONFIG).paramCount(),
    });
    expect(typeof runs[0].checkpoints[0].valLoss).toBe('number');
  });

  it('serves the inference files of a checkpoint, but not the optimizer state', async () => {
    const weights = await get('/api/checkpoints/demo/step-000001/model.safetensors');
    expect(weights.status).toBe(200);
    expect(weights.contentType).toBe('application/octet-stream');
    expect((weights.body as Uint8Array).length).toBeGreaterThan(1000);
    expect((await get('/api/checkpoints/demo/step-000001/meta.json')).contentType).toBe(
      'application/json',
    );
    expect((await get('/api/checkpoints/demo/step-000001/optimizer.safetensors')).status).toBe(404);
    expect((await get('/api/checkpoints/demo/step-000009/meta.json')).status).toBe(404);
  });

  it('serves runs and experiment records', async () => {
    const runs = JSON.parse(text((await get('/api/runs')).body));
    expect(runs).toMatchObject([
      { run: 'demo', config: { run: 'demo' }, hasMetrics: true, metricsBytes: 26 },
    ]);
    expect(typeof runs[0].metricsModifiedMs).toBe('number');
    expect(text((await get('/api/runs/demo/metrics.jsonl')).body)).toBe(
      '{"type":"train","step":1}\n',
    );
    expect(JSON.parse(text((await get('/api/experiments')).body))).toEqual([
      { experiment: 'exp', runId: '2026-01-01', files: ['report.md'] },
    ]);
    const report = await get('/api/experiments/exp/2026-01-01/report.md');
    expect(report.contentType).toContain('text/markdown');
    expect(text(report.body)).toBe('# Report');
  });

  it('returns only the metrics appended after a byte offset (for following a running training)', async () => {
    const all = text((await get('/api/runs/demo/metrics.jsonl')).body);
    const rest = await handleLabRequest(
      '/api/runs/demo/metrics.jsonl',
      roots,
      new URLSearchParams({ from: '10' }),
    );
    expect(text(rest?.body as Uint8Array)).toBe(all.slice(10));
    const none = await handleLabRequest(
      '/api/runs/demo/metrics.jsonl',
      roots,
      new URLSearchParams({ from: '999' }),
    );
    expect((none as { body: Uint8Array }).body.length).toBe(0);
    const bad = await handleLabRequest(
      '/api/runs/demo/metrics.jsonl',
      roots,
      new URLSearchParams({ from: '-1' }),
    );
    expect(bad?.status).toBe(400);
  });

  it('serves prepared token files, and nothing else from data/', async () => {
    const r = await get('/api/data/shakes/val.bin');
    expect(r.status).toBe(200);
    expect(Array.from(r.body as Uint8Array)).toEqual([1, 0, 2, 0]);
    expect((await get('/api/data/shakes/secret.txt')).status).toBe(404);
    expect((await get('/api/data/%2e%2e/outside/report.md')).status).toBe(400);
  });

  it('never leaves its three folders, even when ".." segments would reach a real file', async () => {
    for (const path of [
      '/api/experiments/%2e%2e/outside/report.md', // join(experiments, '..', 'outside', 'report.md')
      '/api/checkpoints/%2e%2e/outside/meta.json',
      '/api/runs/%2e%2e/outside/config.json',
    ]) {
      const r = await get(path);
      expect(r.status, path).toBe(400);
      expect(text(r.body)).not.toContain('SECRET');
    }
  });

  it('rejects other odd paths', async () => {
    for (const path of [
      '/api/checkpoints/../runs/demo/config.json',
      '/api/checkpoints/demo/%2e%2e/meta.json',
      '/api/experiments/exp/..%2F..%2Fsecret/report.md',
      '/api/experiments/.git/x/y',
      '/api/runs/demo/%2Fetc%2Fpasswd',
    ]) {
      const r = await get(path);
      expect([400, 404], path).toContain(r.status);
    }
    expect(await handleLabRequest('/index.html', roots)).toBeNull();
    expect((await get('/api/nope')).status).toBe(404);
  });
});
