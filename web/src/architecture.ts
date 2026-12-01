/**
 * The model's structure as the Model Explorer draws it: embeddings, then each
 * block (attention and MLP sublayers between residual-stream points), then
 * the final LayerNorm and the logits. Every hook site appears exactly once
 * (tests/web/architecture.test.ts checks this against allSites).
 */
import type { ModelConfig } from '../../src/model/config';

export interface SiteNode {
  site: string;
  label: string;
  /** What the activation is, for the tooltip and the panel heading. */
  description: string;
}

export interface Stage {
  title: string;
  /** Residual-stream points and sublayers, in forward order. */
  parts: { title: string | null; sites: SiteNode[] }[];
}

export function architecture(
  config: Pick<ModelConfig, 'nLayer' | 'nHead' | 'dModel' | 'dFF' | 'vocabSize'>,
): Stage[] {
  const { nLayer, nHead, dModel, dFF, vocabSize } = config;
  const dHead = dModel / nHead;
  const site = (name: string, label: string, description: string): SiteNode => ({
    site: name,
    label,
    description,
  });
  const block = (l: number): Stage => {
    const p = `blocks.${l}`;
    return {
      title: `Block ${l}`,
      parts: [
        {
          title: null,
          sites: [
            site(
              `${p}.hook_resid_pre`,
              'resid_pre',
              `residual stream entering block ${l} [T, ${dModel}]`,
            ),
          ],
        },
        {
          title: `Attention (${nHead} heads)`,
          sites: [
            site(`${p}.attn.hook_q`, 'q', `queries per head [${nHead}, T, ${dHead}]`),
            site(`${p}.attn.hook_k`, 'k', `keys per head [${nHead}, T, ${dHead}]`),
            site(`${p}.attn.hook_v`, 'v', `values per head [${nHead}, T, ${dHead}]`),
            site(
              `${p}.attn.hook_pattern`,
              'pattern',
              `attention probabilities per head [${nHead}, T, T]`,
            ),
            site(`${p}.attn.hook_z`, 'z', `pattern · values per head [${nHead}, T, ${dHead}]`),
            site(
              `${p}.attn.hook_out`,
              'out',
              `attention output added to the residual stream [T, ${dModel}]`,
            ),
          ],
        },
        {
          title: null,
          sites: [
            site(
              `${p}.hook_resid_mid`,
              'resid_mid',
              `residual stream after attention [T, ${dModel}]`,
            ),
          ],
        },
        {
          title: `MLP (${dFF} neurons)`,
          sites: [
            site(`${p}.mlp.hook_pre`, 'pre', `neuron inputs, before GELU [T, ${dFF}]`),
            site(`${p}.mlp.hook_post`, 'post', `neuron activations, after GELU [T, ${dFF}]`),
            site(
              `${p}.mlp.hook_out`,
              'out',
              `MLP output added to the residual stream [T, ${dModel}]`,
            ),
          ],
        },
        {
          title: null,
          sites: [
            site(
              `${p}.hook_resid_post`,
              'resid_post',
              `residual stream leaving block ${l} [T, ${dModel}]`,
            ),
          ],
        },
      ],
    };
  };
  return [
    {
      title: 'Embeddings',
      parts: [
        {
          title: null,
          sites: [
            site('hook_embed', 'token embedding', `wte rows of the input tokens [T, ${dModel}]`),
            site(
              'hook_pos_embed',
              'position embedding',
              `wpe rows of positions 0 … T−1 [T, ${dModel}]`,
            ),
          ],
        },
      ],
    },
    ...Array.from({ length: nLayer }, (_, l) => block(l)),
    {
      title: 'Output',
      parts: [
        {
          title: null,
          sites: [
            site(
              'ln_f.hook_normalized',
              'final LayerNorm',
              `normalized residual stream [T, ${dModel}]`,
            ),
            site(
              'hook_logits',
              'logits',
              `next-token scores (tied head: · wteᵀ) [T, ${vocabSize}]`,
            ),
          ],
        },
      ],
    },
  ];
}

export const stageSites = (stages: Stage[]) =>
  stages.flatMap((s) => s.parts.flatMap((p) => p.sites));
