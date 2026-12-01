import { describe, expect, it } from 'vitest';
import { generate } from '../../src/inference/generate';
import { ablationProbe, similarityProbe, steeringProbe } from '../../src/interp/lab';
import { encodeCheckpoint } from '../../src/io/checkpoint';
import { TEST_TINY_CONFIG, withVocab } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { trainBpe } from '../../src/tokenizer/bpe-train';
import { END_OF_TEXT, Tokenizer } from '../../src/tokenizer/tokenizer';
import {
  type FetchData,
  type FetchFile,
  ModelService,
  type TokenEvent,
} from '../../web/src/worker/service';

const tokenizer = new Tokenizer(
  trainBpe('Good night, good night! Parting is such sweet sorrow. '.repeat(6), {
    vocabSize: 290,
    specialTokens: [END_OF_TEXT],
  }),
);
const model = new GPT(withVocab(TEST_TINY_CONFIG, tokenizer.vocabSize), { seed: 'service' });
const files = encodeCheckpoint(model, { tokenizer, run: 'demo' });
/** Serves the checkpoint files from memory, as the worker's fetch would. */
const fetchFile: FetchFile = async (file, as) => {
  const content = files[file as keyof typeof files];
  if (content === undefined) throw new Error(`no ${file}`);
  if (as === 'text') return content as string;
  const bytes = content as Uint8Array;
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
};

async function loaded() {
  const service = new ModelService();
  const info = await service.load('demo/step-000001', fetchFile);
  return { service, info };
}

describe('model worker service', () => {
  it('loads a checkpoint and describes it (parameters, config, hook sites)', async () => {
    const { info } = await loaded();
    expect(info.params).toBe(model.paramCount());
    expect(info.config).toEqual(model.config);
    expect(info.dtype).toBe('f32');
    expect(info.run).toBe('demo');
    expect(info.paramTable.reduce((s, p) => s + p.numel, 0)).toBe(info.params);
    expect(info.paramTable[0]).toEqual({
      name: 'wte',
      shape: [tokenizer.vocabSize, 16],
      numel: tokenizer.vocabSize * 16,
    });
    expect(info.hookSites).toContain('blocks.1.attn.hook_pattern');
  });

  it('gives the same results as the core: tokens, next-token probabilities, generation', async () => {
    const { service } = await loaded();
    const { ids, strings } = service.tokenize('Good night');
    expect(ids).toEqual(tokenizer.encode('Good night'));
    expect(strings.join('')).toBe('Good night');

    const next = service.nextTokens('Good night', 5);
    expect(next).toHaveLength(5);
    expect(next[0]?.prob).toBeGreaterThanOrEqual(next[4]?.prob as number);

    const events: TokenEvent[] = [];
    const options = {
      maxNewTokens: 20,
      temperature: 0.9,
      topK: 30,
      seed: 3,
      stopAtEot: false,
      alternatives: 10,
    };
    const result = service.generate('Good', options, (e) => events.push(e));
    expect(result.ids).toEqual(generate(model, tokenizer, 'Good', options).ids);
    expect(events.map((e) => e.delta).join('')).toBe(result.text);
    // Each event carries what the UI shows: the token, its probability and 10 named alternatives.
    events.forEach((e, i) => {
      const step = result.steps[i];
      expect(e.id).toBe(step?.id);
      expect(e.prob).toBe(step?.prob);
      expect(e.token).toBe(tokenizer.decode([e.id]));
      expect(e.alternatives).toHaveLength(10);
      expect(e.alternatives.map((a) => a.token)).toEqual(
        step?.alternatives.map((a) => tokenizer.decode([a.id])),
      );
    });
  });

  it('projects the token embeddings onto two principal components', async () => {
    const { service } = await loaded();
    const p = service.embeddingPca();
    expect(p.x).toHaveLength(tokenizer.vocabSize);
    expect(p.tokens[100]).toBe(tokenizer.decode([100]));
    expect(p.explained[0]).toBeGreaterThanOrEqual(p.explained[1]);
    expect(p.explained[0] + p.explained[1]).toBeLessThanOrEqual(1);
    const mean = p.x.reduce((a, b) => a + b, 0) / p.x.length;
    expect(Math.abs(mean)).toBeLessThan(1e-4); // centered
  });

  it('summarizes a weight tensor with a histogram', async () => {
    const { service } = await loaded();
    const w = service.weightStats('blocks.0.mlp.w_in', 20);
    const data = Array.from(model.blocks.items[0]?.mlp.w_in.data ?? []);
    expect(w.counts).toHaveLength(20);
    expect(w.counts.reduce((a, b) => a + b, 0)).toBe(data.length);
    expect(w.min).toBe(Math.min(...data));
    expect(w.max).toBe(Math.max(...data));
    expect(w.mean).toBeCloseTo(data.reduce((a, b) => a + b, 0) / data.length, 10);
    expect(w.std).toBeCloseTo(0.02, 2); // GPT-2 init
    expect(() => service.weightStats('nope')).toThrow(/no parameter/);
  });

  it('records with site names and regex patterns', async () => {
    const { service } = await loaded();
    const result = service.record(['Good night', 'sweet sorrow'], {
      sites: ['hook_embed', { regex: 'attn\\.hook_pattern$' }],
      positions: 'last',
      heads: [0],
    });
    expect(result.checkpoint).toBe('demo/step-000001');
    expect(result.inputs.map((i) => i.text)).toEqual(['Good night', 'sweet sorrow']);
    expect([...new Set(result.records.map((r) => r.site))]).toEqual([
      'hook_embed',
      'blocks.0.attn.hook_pattern',
      'blocks.1.attn.hook_pattern',
    ]);
  });

  it('returns only structured-cloneable results (what postMessage needs)', async () => {
    const { service, info } = await loaded();
    expect(structuredClone(info)).toEqual(info);
    const g = service.generate('Good', { maxNewTokens: 5, seed: 1 });
    expect(structuredClone(g)).toEqual(g);
    const r = service.record(['Good'], { sites: [{ regex: 'mlp' }] });
    expect(structuredClone(r)).toEqual(r);
  });

  it('explains what is wrong before a checkpoint is loaded or when a file is missing', async () => {
    const service = new ModelService();
    expect(() => service.tokenize('x')).toThrow(/no checkpoint loaded/);
    await expect(
      service.load('x', async (file, as) =>
        file === 'tokenizer.json' ? Promise.reject(new Error('HTTP 404')) : fetchFile(file, as),
      ),
    ).rejects.toThrow(/404/);
  });

  it('runs the Experiment Lab probes like the core, fetching each dataset split once', async () => {
    const withData = encodeCheckpoint(model, {
      tokenizer,
      data: { dir: 'data/prepared/demo', manifestHash: 'x' },
    });
    const tokens = Uint16Array.from(
      tokenizer.encode('Good night, good night! Parting is such sweet sorrow. '.repeat(20)),
    );
    const fetched: string[] = [];
    const fetchData: FetchData = async (dataset, file) => {
      fetched.push(`${dataset}/${file}`);
      return tokens.slice().buffer;
    };
    const service = new ModelService(fetchData);
    const info = await service.load('demo/step-000002', async (file, as) => {
      const content = withData[file as keyof typeof withData];
      return as === 'text'
        ? (content as string)
        : ((content as Uint8Array).slice().buffer as ArrayBuffer);
    });
    expect(info.dataDir).toBe('data/prepared/demo');
    const generation = { maxNewTokens: 4, temperature: 1, topK: 10, seed: 1 };
    const ablation = {
      prompt: 'Good night',
      layer: 0,
      component: 'neurons' as const,
      indices: [1],
      mode: 'mean' as const,
      targets: [],
      generation,
      meanBatches: 1,
    };
    expect(await service.ablationProbe(ablation)).toEqual(
      ablationProbe(model, tokenizer, tokens, ablation),
    );
    await service.ablationProbe(ablation);
    const steering = {
      layer: 1,
      groupA: ['Good night'],
      groupB: ['sweet sorrow'],
      scale: 2,
      prompt: 'Good',
      generation,
      controlSeed: 'c',
    };
    expect(service.steeringProbe(steering)).toEqual(steeringProbe(model, tokenizer, steering));
    const similarity = {
      pairs: [['good', 'night']] as [string, string][],
      contexts: ['Good {w}!'],
      baselineWordCount: 3,
      randomPairs: 3,
      seed: 's',
      neighbours: [],
    };
    await expect(
      new ModelService(async () => Uint16Array.of(1, 2, 3).buffer).similarityProbe(similarity),
    ).rejects.toThrow(/no checkpoint loaded/);
    const r = await service.similarityProbe(similarity);
    expect(r).toEqual(similarityProbe(model, tokenizer, tokens, similarity));
    expect(structuredClone(r)).toEqual(r);
    expect(fetched).toEqual(['demo/val.bin', 'demo/train.bin']);

    const { service: noData } = await loaded(); // a checkpoint that doesn't name its dataset
    await expect(noData.ablationProbe(ablation)).rejects.toThrow(/does not name the dataset/);
  });
});
