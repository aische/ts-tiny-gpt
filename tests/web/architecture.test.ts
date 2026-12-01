import { describe, expect, it } from 'vitest';
import { allSites } from '../../src/interp/recorder';
import { DEFAULT_CONFIG, TEST_TINY_CONFIG } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { listHookPoints } from '../../src/nn/hooks';
import { architecture, stageSites } from '../../web/src/architecture';

describe('Model Explorer architecture', () => {
  it('reaches every D-6 hook site exactly once, in forward order', () => {
    for (const config of [TEST_TINY_CONFIG, DEFAULT_CONFIG]) {
      expect(stageSites(architecture(config)).map((s) => s.site)).toEqual(allSites(config));
    }
    // …and those are the sites a real forward pass goes through.
    const model = new GPT(TEST_TINY_CONFIG);
    const points = listHookPoints(model.hooks, () => model.forward([1, 2], { B: 1, T: 2 }));
    expect(stageSites(architecture(TEST_TINY_CONFIG)).map((s) => s.site)).toEqual(
      points.map((p) => p.name),
    );
  });

  it('describes each site with the shape it will show', () => {
    const sites = stageSites(architecture(DEFAULT_CONFIG));
    const by = (name: string) => sites.find((s) => s.site === name)?.description;
    expect(by('blocks.2.attn.hook_pattern')).toContain('[4, T, T]');
    expect(by('blocks.0.mlp.hook_post')).toContain('[T, 512]');
    expect(by('hook_logits')).toContain(`[T, ${DEFAULT_CONFIG.vocabSize}]`);
  });
});
